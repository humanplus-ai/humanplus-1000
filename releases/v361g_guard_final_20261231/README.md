# V36.1g Guard Compatibility Final

This repository is the complete code release for the validated V36.1g
Gravity/VI/Fusion compatibility fixes. It is built from the V36.1 World
baseline and the final `world_to_guard_final.patch`.

## Contents

- `code/` and `hp1000-wheel-V36/`: complete processing source tree.
- `patches/world_to_guard_final.patch`: reproducible baseline-to-final diff.
- `tests/smoke.py`: focused compatibility checks.
- `evidence/`: verification report and guard metrics.
- `ops/`: optional ZJU41 GPU scheduler and transfer helpers; these are
  operational tools, not part of the algorithmic patch.
- `demo/guard_contact_window_165405.mp4`: a 1.6-second rendered comparison
  clip showing the output format. It contains no original camera footage.

## Final behavior

- Keeps the production path as the original `shared gravity + drift` flow.
- Keeps mount-angle refinement diagnostic-only by default.
- Avoids in-place normalization of calibration acceleration and preserves the
  physical gravity magnitude in metadata.
- Adds finite-value, timestamp, rotation, fused-pelvis, and map-frame checks.
- Isolates invalid map exports rather than consuming partial map results.
- Includes scene-map, process, anchor, fusion, and ORB table inputs in cache
  fingerprints.
- Keeps both fusion entry points synchronized and includes `model36.py` in the
  published package dependencies.

## Verification

```bash
python3 -B -m compileall -q code hp1000-wheel-V36 ops tests
python3 -B tests/smoke.py .
```

The release intentionally excludes model weights, raw recordings, credentials,
site queues, runtime logs, and generated outputs.

## Scope

This release addresses the known VI/Gravity/Fusion compatibility issues from
the stage-3 handoff. It does not claim a complete RAW-to-SLAM-to-SMPL
end-to-end regression for every recording, or a general solution for global
translation, foot sliding, or hand naturalness.

The patch is only for the validated V36.1 World baseline. Do not apply it to an
unrelated branch with a different scheduler or cache layout.
