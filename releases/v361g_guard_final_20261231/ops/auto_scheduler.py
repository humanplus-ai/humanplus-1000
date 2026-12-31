#!/usr/bin/env python3
"""Conservative, restart-safe scheduler for the ZJU41 stage-3 jobs.

The scheduler deliberately treats every existing attempt as non-retryable.  It
only dispatches a record when its verified input exists, no output or active
dispatch exists, and the record has never been claimed by this scheduler.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any


SCHEMA = "zju41-stage3-scheduler/v1"
TERMINAL = {"SUCCESS", "DEGRADED", "PARTIAL", "FAILED", "ATTEMPTED", "REVIEW", "BLOCKED"}
GOOD_RESULTS = {"SUCCESS", "DEGRADED", "PARTIAL"}
ACTIVE = {"CLAIMED", "RUNNING"}
RECORD_RE = re.compile(r"^LSEQ_[0-9a-f]{12}$")


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text())
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def proc_argv(pid: int) -> list[str] | None:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").decode(errors="replace").split("\0")
    except (FileNotFoundError, PermissionError, OSError):
        return None


@dataclass(frozen=True)
class DispatchProcess:
    pid: int
    records: tuple[str, ...]
    gpus: tuple[int, ...]
    run_id: str
    output_root: str


def active_dispatches(output_root: Path) -> list[DispatchProcess]:
    found: list[DispatchProcess] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        argv = proc_argv(int(entry.name))
        if not argv or not any(Path(part).name == "dispatch.py" for part in argv):
            continue
        try:
            dispatch_index = next(i for i, part in enumerate(argv) if Path(part).name == "dispatch.py")
            records: list[str] = []
            index = dispatch_index + 2  # inputs followed by one or more records
            while index < len(argv) and not argv[index].startswith("-"):
                if RECORD_RE.fullmatch(argv[index]):
                    records.append(argv[index])
                index += 1
            def option(name: str, default: str = "") -> str:
                try:
                    return argv[argv.index(name) + 1]
                except (ValueError, IndexError):
                    return default
            gpu_text = option("--gpus")
            gpus = tuple(int(value) for value in gpu_text.split(",") if value.isdigit())
            run_id = option("--run-id")
            output = option("--output")
        except (ValueError, TypeError):
            continue
        if records and output and Path(output).resolve() == output_root.resolve():
            found.append(DispatchProcess(int(entry.name), tuple(records), gpus, run_id, output))
    return found


def nvidia_sample() -> dict[int, dict[str, int]]:
    command = [
        "nvidia-smi", "--query-gpu=index,memory.used,memory.free,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=15)
    sample: dict[int, dict[str, int]] = {}
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 5:
            continue
        try:
            index, used, free, total, utilization = map(int, fields)
        except ValueError:
            continue
        sample[index] = {"used_mib": used, "free_mib": free, "total_mib": total, "utilization": utilization}
    if not sample:
        raise RuntimeError("nvidia-smi returned no GPU rows")
    return sample


class Scheduler:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.app_root = args.app_root.resolve()
        self.run_root = args.run_root.resolve()
        self.inputs = self.run_root / "inputs"
        self.outputs = self.run_root / "output"
        self.scheduler_root = self.run_root / "scheduler"
        self.labels = self.scheduler_root / "labels"
        self.skip_markers = self.scheduler_root / "skip"
        self.claims = self.scheduler_root / "claims"
        self.log_root = self.scheduler_root / "logs"
        self.state_path = self.scheduler_root / "state.json"
        self.heartbeat_path = self.scheduler_root / "heartbeat.json"
        self.events_path = self.scheduler_root / "events.jsonl"
        self.lock_path = self.scheduler_root / "scheduler.lock"
        self.reservation_path = self.scheduler_root / "reservations.json"
        self.history: dict[int, list[bool]] = {}
        self.last_probe: dict[int, dict[str, int]] = {}

    def log_event(self, event: str, **fields: Any) -> None:
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        record = {"at": utc_now(), "event": event, **fields}
        with self.events_path.open("a") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    def cohort(self) -> dict[str, dict[str, Any]]:
        path = self.app_root / "pilot/cohort.json"
        data = read_json(path)
        if not data or not isinstance(data.get("all"), list):
            raise RuntimeError(f"invalid cohort file: {path}")
        jobs = {}
        for job in data["all"]:
            if isinstance(job, dict) and RECORD_RE.fullmatch(str(job.get("record", ""))):
                jobs[job["record"]] = job
        return jobs

    def verified_records(self) -> set[str]:
        records = set()
        if not self.inputs.is_dir():
            return records
        for folder in self.inputs.iterdir():
            if folder.is_dir() and RECORD_RE.fullmatch(folder.name) and (folder / "verified.json").is_file():
                records.add(folder.name)
        return records

    def output_runs(self, record: str) -> list[Path]:
        folder = self.outputs / record
        return sorted((path for path in folder.iterdir() if path.is_dir()), key=lambda path: path.name) if folder.is_dir() else []

    def inspect_outputs(self, record: str) -> tuple[str | None, str, list[str]]:
        runs = self.output_runs(record)
        statuses: list[str] = []
        names: list[str] = []
        for run in runs:
            names.append(run.name)
            completed = read_json(run / "completed.json")
            if completed and completed.get("status") in GOOD_RESULTS:
                statuses.append(str(completed["status"]))
                continue
            if (run / "fresh/failed.json").is_file() or (run / "failed.json").is_file():
                statuses.append("FAILED")
            else:
                statuses.append("ATTEMPTED")
        if not statuses:
            return None, "", names
        for status in ("SUCCESS", "DEGRADED", "PARTIAL", "FAILED", "ATTEMPTED"):
            if status in statuses:
                return status, "existing output or attempt", names
        return "ATTEMPTED", "existing output or attempt", names

    def probe_stable(self, reserved: set[int]) -> dict[int, dict[str, int]]:
        samples: list[dict[int, dict[str, int]]] = []
        for number in range(max(1, self.args.stable_samples)):
            sample = nvidia_sample()
            samples.append(sample)
            self.last_probe = sample
            if number + 1 < self.args.stable_samples:
                time.sleep(self.args.stable_delay)
        available: dict[int, dict[str, int]] = {}
        for index in sorted(samples[0]):
            values = [sample.get(index) for sample in samples]
            stable = all(value is not None for value in values) and all(
                value["free_mib"] >= self.args.min_free_mib
                and value["used_mib"] <= self.args.max_used_mib
                and value["utilization"] <= self.args.max_utilization
                for value in values if value is not None
            )
            self.history[index] = [stable]
            if stable and index not in reserved:
                available[index] = samples[-1][index]
        return available

    def process_reservations(self, dispatches: list[DispatchProcess]) -> tuple[set[int], dict[str, DispatchProcess]]:
        reserved: set[int] = set()
        by_record: dict[str, DispatchProcess] = {}
        for process in dispatches:
            reserved.update(process.gpus)
            for record in process.records:
                by_record[record] = process
        return reserved, by_record

    def write_label(self, record: str, label: dict[str, Any]) -> None:
        label = {"schema": SCHEMA, "record": record, **label, "updated_at": utc_now()}
        path = self.labels / f"{record}.json"
        atomic_json(path, label)
        marker = self.skip_markers / record
        if label.get("do_not_process", True):
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
        else:
            marker.unlink(missing_ok=True)
        input_label = self.inputs / record / ".scheduler-label.json"
        if input_label.parent.is_dir():
            atomic_json(input_label, label)

    def record_label(self, record: str, job: dict[str, Any], status: str, reason: str, **extra: Any) -> dict[str, Any]:
        return {
            "status": status,
            "reason": reason,
            "number": job.get("number"),
            "relative": job.get("relative"),
            "input_verified": (self.inputs / record / "verified.json").is_file(),
            "ready_to_process": status == "READY",
            "do_not_process": status != "READY",
            "processing_allowed": status == "READY",
            "terminal": status in TERMINAL,
            **extra,
        }

    def scan(self, dispatches: list[DispatchProcess], probe: dict[int, dict[str, int]] | None) -> tuple[dict[str, Any], list[str]]:
        jobs = self.cohort()
        records = set(self.verified_records())
        records.update(path.name for path in self.inputs.iterdir() if path.is_dir() and RECORD_RE.fullmatch(path.name))
        records.update(path.name for path in self.outputs.iterdir() if path.is_dir() and RECORD_RE.fullmatch(path.name))
        records.update(path.stem for path in self.labels.glob("LSEQ_*.json") if RECORD_RE.fullmatch(path.stem))
        reserved, active_by_record = self.process_reservations(dispatches)
        labels: dict[str, Any] = {}
        ready: list[str] = []
        for record in sorted(records):
            job = jobs.get(record, {"record": record})
            if record in active_by_record:
                process = active_by_record[record]
                label = self.record_label(record, job, "RUNNING", "active dispatch process", pid=process.pid,
                                           run_id=process.run_id, gpus=list(process.gpus), output_root=process.output_root)
            else:
                existing, reason, runs = self.inspect_outputs(record)
                claim = read_json(self.claims / f"{record}.json")
                if existing:
                    label = self.record_label(record, job, existing, reason, output_runs=runs)
                elif claim:
                    label = self.record_label(record, job, "ATTEMPTED", "scheduler claim exists; automatic retry disabled",
                                              claim=claim)
                elif not (self.inputs / record / "verified.json").is_file():
                    label = self.record_label(record, job, "BLOCKED", "verified.json is missing")
                elif record not in jobs:
                    label = self.record_label(record, job, "REVIEW", "record is absent from pilot/cohort.json")
                else:
                    label = self.record_label(record, job, "READY", "verified input with no prior attempt")
                    ready.append(record)
            labels[record] = label
            self.write_label(record, label)
        state = {
            "schema": SCHEMA,
            "host": os.uname().nodename,
            "updated_at": utc_now(),
            "run_root": str(self.run_root),
            "records": labels,
            "active_dispatches": [process.__dict__ for process in dispatches],
            "gpu_probe": probe or {},
            "reserved_gpus": sorted(reserved),
        }
        return state, ready

    def launch(self, record: str, gpus: list[int], job: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        claim_path = self.claims / f"{record}.json"
        claim = {
            "schema": SCHEMA,
            "record": record,
            "claimed_at": utc_now(),
            "scheduler_pid": os.getpid(),
            "gpus": gpus,
            "run_id": self.next_run_id(record),
        }
        claim_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(claim_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            self.log_event("skip_claimed", record=record)
            return
        with os.fdopen(fd, "x") as stream:
            stream.write(json.dumps(claim, ensure_ascii=False, indent=2) + "\n")
        run_id = claim["run_id"]
        log_path = self.log_root / f"{record}.{run_id}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        model = os.environ.get("MODEL") or str(self.app_root.parent / "models/model.zip")
        female = os.environ.get("HP_FEMALE_MODEL") or str(self.app_root.parent / "assets/smplh/female/model.npz")
        command = [sys.executable, "-Bu", str(self.app_root / "dispatch.py"), str(self.inputs), record,
                   "--output", str(self.outputs), "--gpus", ",".join(map(str, gpus)), "--leases",
                   str(self.app_root / "leases"), "--run-id", run_id, "--workers", "1", "--model", model,
                   "--female-model", female]
        environment = dict(os.environ, HP_GPU_ALLOW=','.join(map(str, gpus)), CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1")
        try:
            with log_path.open("x") as log:
                process = subprocess.Popen(command, cwd=self.app_root, env=environment, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
        except Exception as error:
            claim["launch_error"] = f"{type(error).__name__}: {error}"
            atomic_json(claim_path, claim)
            self.log_event("launch_failed", record=record, reason=claim["launch_error"])
            return False, claim
        claim.update(pid=process.pid, log=str(log_path), launched_at=utc_now())
        atomic_json(claim_path, claim)
        self.log_event("launched", record=record, pid=process.pid, gpus=gpus, run_id=run_id, log=str(log_path))
        return True, claim

    def next_run_id(self, record: str) -> str:
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d%H%M%S")
        suffix = record[-6:]
        return f"{self.args.run_id_prefix}_{stamp}_{suffix}"[:80]

    def cycle(self) -> dict[str, Any]:
        dispatches = active_dispatches(self.outputs)
        reserved, _ = self.process_reservations(dispatches)
        probe = self.probe_stable(reserved) if not self.args.no_gpu_probe else {}
        state, ready = self.scan(dispatches, self.last_probe if not self.args.no_gpu_probe else probe)
        launched: list[str] = []
        available = sorted(probe)
        slots = max(0, self.args.max_jobs - sum(1 for process in dispatches if process.output_root == str(self.outputs)))
        while ready and len(available) >= self.args.gpus_per_job and len(launched) < slots:
            record = ready.pop(0)
            gpus = available[:self.args.gpus_per_job]
            available = available[self.args.gpus_per_job:]
            if not self.args.dry_run:
                launched_ok, claim = self.launch(record, gpus, self.cohort()[record])
                status = "CLAIMED" if launched_ok else "FAILED"
                reason = "scheduler claimed; waiting for dispatch process" if launched_ok else claim["launch_error"]
                claimed = self.record_label(record, self.cohort()[record], status, reason,
                                            gpus=gpus, run_id=claim.get("run_id"), claim=claim)
                state["records"][record] = claimed
                self.write_label(record, claimed)
            launched.append(record)
            self.log_event("would_launch" if self.args.dry_run else "claimed", record=record, gpus=gpus)
        state["launched_or_claimed"] = launched
        state["available_after_allocation"] = available
        state["available_before_allocation"] = sorted(probe)
        atomic_json(self.state_path, state)
        heartbeat = {"schema": SCHEMA, "pid": os.getpid(), "at": utc_now(), "state": str(self.state_path),
                     "records": len(state["records"]), "launched_or_claimed": launched,
                     "next_scan_seconds": self.args.interval, "dry_run": self.args.dry_run}
        atomic_json(self.heartbeat_path, heartbeat)
        return heartbeat

    def run(self) -> int:
        self.scheduler_root.mkdir(parents=True, exist_ok=True)
        self.inputs.mkdir(parents=True, exist_ok=True)
        self.outputs.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("scheduler already running", file=sys.stderr)
                return 2
            while True:
                try:
                    heartbeat = self.cycle()
                    print(json.dumps(heartbeat, ensure_ascii=False), flush=True)
                except Exception as error:
                    failure = {"schema": SCHEMA, "pid": os.getpid(), "at": utc_now(),
                               "error": f"{type(error).__name__}: {error}"}
                    atomic_json(self.heartbeat_path, failure)
                    self.log_event("cycle_failed", reason=failure["error"])
                    print(json.dumps(failure, ensure_ascii=False), file=sys.stderr, flush=True)
                    if self.args.once:
                        return 1
                if self.args.once:
                    return 0
                time.sleep(self.args.interval)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--app-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--run-root", type=Path, default=Path(os.environ.get("ZJU_RUN", "work/v361g_guard41_1231")))
    parser.add_argument("--interval", type=int, default=45)
    parser.add_argument("--stable-samples", type=int, default=3)
    parser.add_argument("--stable-delay", type=float, default=3.0)
    parser.add_argument("--min-free-mib", type=int, default=12 * 1024)
    parser.add_argument("--max-used-mib", type=int, default=4 * 1024)
    parser.add_argument("--max-utilization", type=int, default=20)
    parser.add_argument("--gpus-per-job", type=int, default=2, choices=range(2, 9))
    parser.add_argument("--max-jobs", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--run-id-prefix", default="gravity361g_guard41_auto")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-gpu-probe", action="store_true")
    parser.add_argument("--once", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(Scheduler(parse_args()).run())
