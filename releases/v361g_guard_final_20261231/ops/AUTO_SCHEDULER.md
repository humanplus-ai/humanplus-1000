# ZJU41 stage-3 automatic scheduling

`auto_scheduler.py` is an independent controller for the isolated
`v361g_guard41_1231` deployment. It does not modify or restart an existing
`dispatch.py` process.

## Input and output contract

The controller scans only `work/v361g_guard41_1231/inputs/<LSEQ>/` on ZJU41.
An input is eligible only when `verified.json` exists and there is no active
dispatch, prior output, prior failure, or scheduler claim for that LSEQ. Every
claim is permanent for this controller: a failed or interrupted attempt is
labelled and is never automatically retried with a new run ID.

Other programs can avoid reading a record by checking either of these files:

- `work/v361g_guard41_1231/scheduler/labels/<LSEQ>.json`
- `work/v361g_guard41_1231/inputs/<LSEQ>/.scheduler-label.json`

The JSON field `do_not_process` is the primary skip flag. `ready_to_process`
and `processing_allowed` are true only for `READY`. A zero-byte marker at
`work/v361g_guard41_1231/scheduler/skip/<LSEQ>` is also created for every
non-`READY` record, so a shell-side scanner need not parse JSON.

The aggregate state is
`work/v361g_guard41_1231/scheduler/state.json`; operational events are appended
to `scheduler/events.jsonl`, and the liveness record is
`scheduler/heartbeat.json`.

## Status values

`READY` is dispatchable. `CLAIMED` and `RUNNING` are protected from duplicate
dispatch. `SUCCESS`, `DEGRADED`, and `PARTIAL` reflect a completed output.
`FAILED`, `ATTEMPTED`, `REVIEW`, and `BLOCKED` are non-retryable until a human
reviews them.

## GPU policy

Before dispatch, the controller samples `nvidia-smi` three times, requires at
least 12 GiB free, no more than 4 GiB used, and no more than 20% utilization,
and excludes GPUs declared by active dispatches. The default allocation is two
disjoint GPUs per job, up to four concurrent jobs. These limits are command
line options and can be made more conservative without changing the labels.
