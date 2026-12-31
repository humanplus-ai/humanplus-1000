set -eo pipefail
umask 077
ulimit -c 0
deploy=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
base=/data1/hp1000/V1.5.1-eight
export B="$deploy" PILOT="$deploy/pilot" CODE="$deploy/code" RUNTIME="$base/runtime"
export ENGINE="$CODE/engine" PAIR="$CODE/smpl_v82_pair"
export V8="$PAIR/orig/vidi_ik_v8" Z="$PAIR/orig/smpl_opt_v2" BENCH="$PAIR/src/base"
export GAIT_PYTHON="$base/venv/bin/python" V27_EXTRA_PYTHONPATH="$base/site-extra"
export MODEL="$deploy/hp1000-wheel-V36/v29_gait/v27_source_20261229/support/model.zip"
export LEASES=/data1/hp1000/scheduler-v151-eight/leases
export HP_FEMALE_MODEL="$base/data/models/smplh_official_16beta_20261120/female/model.npz"
export HP_FEMALE_SHA256=fc10da26f7fc1d5a913c1fba57ed67a84ab9c55e5391c653c983d57acf1a39d2
export PATH="$base/media/bin:$base/venv/bin:$PATH"
export PYTHONPATH="$CODE:$deploy/hp1000-wheel-V36/v32_quality:$ENGINE:$CODE/smpl_v94_stance:$CODE/v23:$base/site-extra:$RUNTIME/FGP"
export LD_LIBRARY_PATH="$base/depth-deps:$RUNTIME/ORB_SLAM3/Thirdparty/DBoW2/lib:$RUNTIME/ORB_SLAM3/Thirdparty/g2o/lib"
export EGOGARMENT_FGP_ROOT="$RUNTIME/FGP" EGOGARMENT_FAST_FOUNDATION_ROOT="$RUNTIME/Fast-FoundationStereo"
export EGOGARMENT_VIDIHAND2_ROOT="$RUNTIME/.vidihand2" MANO_DIR="$RUNTIME/.vidihand2/weights/vidi/mano"
export EGOGARMENT_ORB_SENSOR=stereo EGOGARMENT_SLAM_METHOD=orbslam3
export EGOGARMENT_INCLUDE_CALIBRATION_PREFIX=auto EGOGARMENT_WORLD_ALIGNMENT=board
export EGOGARMENT_ANCHOR_GROUND_HEIGHT=false EGOGARMENT_MOTION_VARIANT=contact_window
export SMPL_CORNER_WORKERS="${SMPL_CORNER_WORKERS:-16}" SMPL_MJPEG_SELECT=1 SMPL_DEPTH_PACK=1 SMPL_DEPTH_PACKETS=1 SMPL_NATIVE_PACK=1
export HP_PARALLEL_DEPTH="${HP_PARALLEL_DEPTH:-1}"
export CUDA_VISIBLE_DEVICES='' CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=5
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=2 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PIP_NO_INDEX=1
export XDG_CACHE_HOME="$deploy/cache" TMPDIR="$deploy/tmp" TORCH_HOME="$deploy/cache/torch"
export MPLCONFIGDIR="$deploy/cache/mpl" CUDA_CACHE_PATH="$deploy/cache/cuda" TRITON_CACHE_DIR="$deploy/cache/triton"
unset EGOFORCE_PYTHON EGOGARMENT_BOARD_SETUP EGOGARMENT_BOARD EGOGARMENT_ORB_VI_TRANSLATION
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR" "$MPLCONFIGDIR" "$deploy/locks"

export V36_PACKAGES_ROOT="$RUNTIME/data"
