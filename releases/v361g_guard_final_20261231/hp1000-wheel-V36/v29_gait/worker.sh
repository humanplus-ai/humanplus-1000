#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
base=$(realpath ..)
export V27_EXTRA_PYTHONPATH="${V27_EXTRA_PYTHONPATH:-$base/recovery/raw5/step_speed/round2/jsondep:$base/recovery/raw5/opencv4:$base/recovery/pydeps:/mnt/data_pool/jiajun/runs/lab4_original_reconstruction_20261102_v3/runtime_dependencies}"
source v27_source_20261229/v27_motion/env.sh
export S="$1" EGOGARMENT_SMPL_BETA_PROFILE="$2"
export T="$RUN24/fresh/processed/$S" OUT="$RUN24/fresh/vidi/$S"
export EGOGARMENT_SESSIONS_ROOT="$W/raw" EGOGARMENT_PROCESSED_ROOT="$RUN24/fresh/processed"
export EGOGARMENT_SESSION_CAPTURE="$S" EGOGARMENT_SESSION_PROCESSED="$S"
shift 2
exec "${GAIT_PYTHON:-/home/jiajun/miniconda3_jiajun/envs/human2robot_jiajun/bin/python}" "$@"
