set -euo pipefail
umask 077
ulimit -c 0
export RUN24=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /data/jiajun/runs/smpl_20261219/recovery/raw5/gpu_hour_1222/env.sh
export ENGINE="$W/smpl_opt_v3/engine" EGOGARMENT_FGP_ROOT="$W/arch_v1/engine/FGP"
export X="$RUN24/$BATCH" EGOGARMENT_SESSION_CAPTURE="$S" EGOGARMENT_SESSION_PROCESSED="$S"
export REF="$X" H="$X" T="$X/processed/$S" OUT="$X/vidi/$S" EGOGARMENT_PROCESSED_ROOT="$X/processed"
export EGOGARMENT_HEAD_DEVICE_ID="$DEVICE" EGOGARMENT_BOARD="$BOARD"
if [[ $BOARD == small ]]; then export EGOGARMENT_BOARD_SETUP=small_floor_60cm; fi
export SMPL_MJPEG_SELECT=1 SMPL_CORNER_WORKERS=5 SMPL_ORB_OFFLINE_ORDER=0
export LD_LIBRARY_PATH="$W/lib:$ENGINE/deps:$LD_LIBRARY_PATH" PYTHONPATH="$RUN24:$ENGINE:$PYTHONPATH"
export TMPDIR="$X/tmp/$S/$STEP" TMP="$X/tmp/$S/$STEP" TEMP="$X/tmp/$S/$STEP" XDG_CACHE_HOME="$X/cache" MPLCONFIGDIR="$X/tmp/$S/$STEP/mpl" CUDA_CACHE_PATH="$X/cache/cuda" YOLO_CONFIG_DIR="$X/cache/yolo" TORCHINDUCTOR_CACHE_DIR="$X/cache/inductor" TRITON_CACHE_DIR="$X/cache/triton" NUMBA_CACHE_DIR="$X/cache/numba"
export OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=2
unset EGOFORCE_PYTHON
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$T/orbslam3" "$X/cache"
cd "$ENGINE"
