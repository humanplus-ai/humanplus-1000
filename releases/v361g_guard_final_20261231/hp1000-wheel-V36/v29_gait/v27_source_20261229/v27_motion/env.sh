#!/usr/bin/env bash
export RUN27=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export V27_ROOT=${RUN27%/*}
export RUN25="$V27_ROOT/v25_joint" RUN24="$V27_ROOT/v24_raw5"
export W="$V27_ROOT/support/raw5"
export ENGINE="$W/smpl_opt_v3/engine" V8="$W/vidi_ik_v8"
export LC_ALL=C.UTF-8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$RUN27:$V27_ROOT/v26_arm:$V27_ROOT:$RUN25:$RUN24:$W/v94_stance/repo/scripts/smpl_v94_stance:$V27_ROOT/v23_blue5_hiphi:$V8/src:$ENGINE:$RUN24/joint_index:$V27_ROOT/v18_panel:$V27_ROOT/v18_vi${V27_EXTRA_PYTHONPATH:+:$V27_EXTRA_PYTHONPATH}"
export OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=2 NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TMPDIR="$RUN27/tmp" XDG_CACHE_HOME="$RUN27/tmp/cache" MPLCONFIGDIR="$RUN27/tmp/mpl"
mkdir -p -- "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR"

v27_session() {
    local key=$1
    local -a sessions=("$RUN24"/fresh/processed/session_*_"$key")
    if [[ ! $key =~ ^(160259|171642|165405|141331|115027)$ || ${#sessions[@]} != 1 || ! -f ${sessions[0]}/fused.pt ]]; then
        printf '找不到唯一的 V24 会话：%s\n' "$key" >&2
        return 1
    fi
    export T=${sessions[0]} S=${sessions[0]##*/}
    export OUT="$RUN24/fresh/vidi/$S"
    export EGOGARMENT_SESSIONS_ROOT="$W/raw" EGOGARMENT_PROCESSED_ROOT="$RUN24/fresh/processed"
    export EGOGARMENT_SESSION_CAPTURE="$S" EGOGARMENT_SESSION_PROCESSED="$S"
    export EGOGARMENT_SMPL_BETA_PROFILE=male_171
}
