# V36.1g Guard Compatibility · Session / VI revision (2027-01-02)

This compatibility snapshot uses **single-pass shared gravity**, not the
conditional retry recommended in the historical report. No matched end-to-end
quality regression for this snapshot is included. Do not use the historical
metrics as production acceptance results.

## Contents

- `code/` and `hp1000-wheel-V36/`: processing adapters and backend sources;
  the matching external engine, `record_stage.py`, models and site runtime are required.
- `patches/world_to_guard_final.patch`: reproducible baseline-to-final diff.
- `tests/`: manifest, compatibility and isolated CPU fusion checks.
- `evidence/`: historical conditional-retry report and verification JSON.
- `ops/`: optional ZJU41 GPU scheduler and transfer helpers; these are
  operational tools, not part of the algorithmic patch.
- `demo/guard_contact_window_165405.mp4`: a 1.6-second rendered comparison
  clip showing the output format. It contains no original camera footage.

## Final behavior

- Uses the World baseline's `shared gravity + drift` path once. The gravity
  gain is zero through 15°, smooth to 35°, then full. This is not a retry
  threshold. The backend pelvis protection is a separate operation.
- `initial_pelvis_max_deg` measures the only pass, after shared correction.
  `gravity_retry=false`, `gravity_guard='diagnostic_only'` and
  `gravity_guard_triggered=false` are fixed; they do not rule out anomalies.
  The historical experiment instead fused drift-only first and retried from
  original observations if gravity error >15° and pelvis error >35° occurred
  on the same valid frame. Its first-pass angles are not interchangeable.
- Keeps mount-angle refinement diagnostic-only by default.
- Avoids in-place normalization of calibration acceleration and preserves the
  physical gravity magnitude in metadata.
- Adds finite-value, timestamp, rotation, fused-pelvis, and map-frame checks.
- Isolates invalid map exports rather than consuming partial map results.
- Includes scene-map, process, anchor, fusion, and ORB table inputs in cache
  fingerprints.
- Keeps both fusion entry points synchronized and includes `model36.py` in the
  published package dependencies.

## Session and native VI changes

Resolve board geometry and placement from `Parameter/calibration_board.json`.
For geometry-only L records use the authorized `LSequence.csv` next to the
L-Sequence tree under `SMPL_L_20261230_2226`, or set `HP_LSEQUENCE_CSV` to its
absolute path (required for detached archives without placement). An explicit
stereo placement can be used with a warning. No inferred wall distance from
board size or legacy labels. Floor uses heel-to-center; vertical uses heel-to-wall.
Missing first-corner height is flagged as assumed. Check `board_binding.json`
and the route's geometry binding. Unconfirmed placement requires review.
Only `unsupported_board` can be re-evaluated; site transfer policies are unchanged.
The archive dispatcher may restore missing shape from a verified registry object
into a new work directory, never into source recordings.

Multiple final VI maps no longer invalidate an otherwise usable track. Each
new map is rigidly anchored at the last valid pose of the preceding segment;
revisits reuse its transform. This does not recover motion across a gap or
establish global registration. Inspect `warning_vi`, `map_id`, `atlas_stitch`
and the original native frame table. Preserve discontinuities in analysis.

Tracking is **VI only** (`ORB_SLAM3 IMU_STEREO`). No visual fallback, even
after a worker crash. `--fresh` requires matching `geometry.json`, `route.json`
with `policy=vi_only`, final VI metadata and an IMU audit. Use `STEP=vi`, not
the disabled `visual` entry point. `vi` and `warning_vi` are the only routes.
Warnings downgrade an otherwise successful record to `DEGRADED`, preserving
`PARTIAL`. A failed tracking worker leaves `orbslam3/vi_failure.json`, not a
success route. A failed recording does not cancel other recordings in the batch.

For internal head IMU intervals longer than 1.5 times the measured median
period, interpolate acceleration and angular velocity between measured endpoints.
Do not change the raw files or extrapolate. See `vi_precheck.json` (record
precheck), `slam_metadata.json` → `vi.input_audit` (actual repairs, including
gaps over 100 ms), and the `imu_review` warning. Long interpolations cannot
recover unobserved motion. Identical duplicate samples are deduplicated;
conflicting ones fail. A single uncovered tail frame may be excluded. Missing
IMU, insufficient coverage or excitation, failed initialization/BA2, or no
usable final pose can still prevent reconstruction. Do not treat a checkpoint
as validated VI.
Use a new run directory and runtime ID. No production recording was rerun.

## Verification

Run from this directory on a clean LF checkout. The smoke test requires
NumPy; the isolated behavior test also requires PyTorch and SciPy. It uses
synthetic rotations and substitutes for SLAM, drift estimation and Stage A.

```bash
sha256sum -c --quiet adapted.sha256
(cd hp1000-wheel-V36 && sha256sum -c --quiet SHA256SUMS)
python3 -B -m compileall -q code hp1000-wheel-V36 ops tests
python3 -B tests/smoke.py .
python3 -B tests/test_fusion.py
PYTHONPATH="$ENGINE:$(dirname "$ENGINE")" "$PY" -B tests/test_session_vi.py
PYTHONPATH="$ENGINE" "$PY" -B hp1000-wheel-V36/v36_release/check_adaptive.py
```

`ENGINE` points to the matching engine, with `record_stage.py` in its parent;
`PY` is the reconstruction interpreter. The 83,625-frame test feeds synthetic
native export data; it does not run tracking, model inference or a real recording.

The outer manifest covers 124 World payload files including the inner
manifest, not the release extras such as tests, evidence, ops or the patch.
The inner manifest covers 89 files. The patch targets only the extracted
`batch361g_world.zip` (SHA-256
`f54bc303d60223e58c93d9fa02d5f0f7a4c47014e61100230f3f573a109d9979`).
Apply it once with `git apply` from the extracted root, not on this snapshot.
It includes both manifests. Verify both before accepting the payload.

The release intentionally excludes model weights, raw recordings, credentials,
site queues, runtime logs, and generated outputs.

## Scope

This release addresses the known VI/Gravity/Fusion compatibility issues from
the stage-3 handoff. It does not claim a complete RAW-to-SLAM-to-SMPL
end-to-end regression for every recording, or a general solution for global
translation, foot sliding, or hand naturalness.

The patch is only for that V36.1 World baseline. Do not apply it to an
unrelated branch with a different scheduler or cache layout.
