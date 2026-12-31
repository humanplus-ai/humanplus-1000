#!/usr/bin/env python3
"""Wait for both relays, then safely feed the ZJU41 stage-3 scheduler.

The frozen ZJU41 expansion has seven records beyond #58.  #3 is already known
to be running on the cloud and is intentionally excluded.  The remaining six
records are downloaded one at a time only after the cloud queue confirms that
the record is still PENDING and has no active download/process.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
R2 = HERE / "r2_gpfs.py"
SESSION = ROOT / "recovery/raw5/cluster_move/zju41_8/session.py"
STATE = HERE / "expand_queue_state.json"
LOG = HERE / "logs" / "expand_queue.log"
RECORDS = [
    "LSEQ_5ebb6b93470e",  # #7
    "LSEQ_1fc3759eaf7e",  # #32
    "LSEQ_d08f237d411f",  # #171
    "LSEQ_04d74a4dafbf",  # #168
    "LSEQ_fe9e734f9113",  # #17
    "LSEQ_c7edbe8ff035",  # #2
]
KNOWN_CLOUD_RUNNING = {"LSEQ_503a09ebdd7b"}  # #3; never transfer it here.
POLL_SECONDS = 60


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def load() -> dict:
    if STATE.is_file():
        try:
            data = json.loads(STATE.read_text())
            if isinstance(data, dict) and data.get("records") == RECORDS:
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {
        "schema": "zju41-expand-queue/v1",
        "created_at": now(),
        "updated_at": now(),
        "records": RECORDS,
        "known_cloud_running": sorted(KNOWN_CLOUD_RUNNING),
        "jobs": {record: {"status": "WAITING", "attempts": 0} for record in RECORDS},
    }


def save(state: dict) -> None:
    state["updated_at"] = now()
    STATE.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(STATE)


def alive(pid: object) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError, TypeError, ValueError):
        return False
    return True


def log(message: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"{now()} {message}"
    with LOG.open("a") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def session_ready() -> bool:
    result = subprocess.run([sys.executable, "-IB", str(SESSION), "check"],
                            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            timeout=25)
    return result.returncode == 0


def cloud_snapshot(records: set[str]) -> dict | None:
    code = (
        "import json, sys; "
        "sys.path.insert(0, 'assignment_20261231'); "
        "import refresh; "
        f"print(json.dumps(refresh.query('cloud', {records!r}), ensure_ascii=False))"
    )
    try:
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT,
                                capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode:
        return None
    try:
        return json.loads(result.stdout.splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return None


def cloud_decision(snapshot: dict, record: str) -> tuple[str, str]:
    queues = snapshot.get("queues", {})
    queue = queues.get("first189_20261231", {})
    status = queue.get(record)
    active = {
        entry[0]
        for entry in snapshot.get("active", [])
        if isinstance(entry, (list, tuple)) and entry
    }
    downloads = set(snapshot.get("downloads", []))
    if record in active or record in downloads:
        return "EXTERNAL_ACTIVE", "cloud process/download observed"
    if status == "PENDING":
        return "SAFE", "cloud first189 queue is PENDING with no active process/download"
    if status in {"SUCCESS", "DEGRADED", "PARTIAL", "FAILED", "BLOCKED", "REVIEW", "RUNNING"}:
        return "EXTERNAL_ATTEMPT", f"cloud queue status is {status}"
    return "UNKNOWN", f"cloud queue status is {status!r}"


def remote_input(record: str) -> dict | None:
    code = (
        "from pathlib import Path; import json; "
        f"record={record!r}; "
        "p=Path('work/v361g_guard41_1231/inputs')/record; "
        "o=Path('work/v361g_guard41_1231/output')/record; "
        "c=Path('work/assignment_189')/(record+'.claim'); "
        "print(json.dumps({'input_dir':p.is_dir(),'verified':(p/'verified.json').is_file(),"
        "'lock':(p/'.download.lock').is_file(),'parts':sorted(x.name for x in p.glob('*.part')),"
        "'output':o.is_dir(),'claim':c.is_file()}, separators=(',',':')))"
    )
    try:
        result = subprocess.run([sys.executable, "-IB", str(SESSION), "exec", f"python3 -B -c {json.dumps(code)}"],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode:
        return None
    try:
        return json.loads(result.stdout.splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return None


def download(record: str, state: dict) -> int:
    job = state["jobs"][record]
    job.update(status="DOWNLOADING", owned=True, started_at=now(), attempts=job.get("attempts", 0) + 1)
    save(state)
    log(f"START {record} attempt={job['attempts']}")
    log_path = HERE / "logs" / f"expand_{record}.log"
    with log_path.open("a") as stream:
        process = subprocess.Popen([sys.executable, "-IB", str(R2), record, "--via", "41", "--full"],
                                   cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        job["pid"] = process.pid
        save(state)
        code = process.wait()
    job.pop("pid", None)
    if code == 0:
        job.update(status="DOWNLOADED", finished_at=now(), reason="verified input receipt created")
        save(state)
        log(f"DONE {record}")
    else:
        job.update(status="WAITING", last_error=f"r2_gpfs exit {code}", last_failed_at=now())
        save(state)
        log(f"RETRY_LATER {record} exit={code}")
    return code


def main() -> int:
    state = load()
    save(state)
    log("QUEUE_STARTED records=" + ",".join(RECORDS))
    while True:
        pending = [record for record in RECORDS if state["jobs"][record]["status"] in {"WAITING", "DOWNLOADING"}]
        if not pending:
            log("QUEUE_COMPLETE")
            return 0
        active = []
        for record in pending:
            job = state["jobs"][record]
            if job.get("status") != "DOWNLOADING":
                continue
            pid = job.get("pid")
            if alive(pid):
                active.append((record, pid))
            else:
                job.update(status="WAITING", last_error="download process disappeared; resume same owned partial")
                job.pop("pid", None)
                save(state)
                log(f"RESUME_AFTER_EXIT {record}")
        if active:
            log("WAIT_EXISTING " + ",".join(f"{record}:pid={pid}" for record, pid in active))
            time.sleep(POLL_SECONDS)
            continue
        if not session_ready():
            log("WAIT_RELAY zju41 route/ctl unavailable")
            time.sleep(POLL_SECONDS)
            continue
        snapshot = cloud_snapshot(set(pending))
        if snapshot is None:
            log("WAIT_CLOUD cloud queue unavailable; no transfer started")
            time.sleep(POLL_SECONDS)
            continue
        progressed = False
        for record in pending:
            decision, reason = cloud_decision(snapshot, record)
            job = state["jobs"][record]
            job["cloud_check_at"] = now()
            job["cloud_decision"] = decision
            job["cloud_reason"] = reason
            if decision == "SAFE":
                remote = remote_input(record)
                if remote is None:
                    log(f"WAIT_REMOTE {record} ZJU41 input preflight unavailable")
                    continue
                job["remote_preflight"] = remote
                owned_partial = (
                    bool(job.get("owned"))
                    and bool(remote.get("input_dir"))
                    and bool(remote.get("parts"))
                    and not remote.get("verified")
                    and not remote.get("output")
                    and not remote.get("claim")
                )
                blocking_state = (
                    remote.get("verified")
                    or remote.get("output")
                    or remote.get("claim")
                    or (remote.get("input_dir") and not owned_partial)
                    or (remote.get("lock") and not owned_partial)
                )
                if blocking_state:
                    job.update(status="BLOCKED_REMOTE", reason=f"ZJU41 preflight found existing state: {remote}")
                    save(state)
                    log(f"SKIP_REMOTE {record} existing input/claim/output state={remote}")
                    continue
                download(record, state)
                progressed = True
                break
            if decision in {"EXTERNAL_ACTIVE", "EXTERNAL_ATTEMPT"}:
                job.update(status="BLOCKED_EXTERNAL", reason=reason)
                log(f"SKIP {record} {reason}")
            else:
                log(f"WAIT {record} {reason}")
            save(state)
        if not progressed:
            time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    raise SystemExit(main())
