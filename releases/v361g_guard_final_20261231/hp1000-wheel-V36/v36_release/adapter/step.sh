source "$(dirname "$0")/env.sh"
strict="$ENGINE/scripts/smpl_strict/one.py"
case "$STEP" in
    imu) exec "$PY" -Bu "$strict" 1;;
    stereo) exec "$PY" -Bu "$RUN24/adaptive.py" select;;
    repair) "$PY" -Bu "$RUN24/calibrate.py"; exec "$PY" -Bu "$strict" 3;;
    lip) PYTHONPATH="$W/v8_exact_1222/src:$PYTHONPATH" "$PY" -Bu -c 'import fgp_fast; fgp_fast.entry._denoise_canonical_imu=fgp_fast.fast; fgp_fast.entry.main()'; exec "$PY" -Bu "$strict" 6;;
    mount) "$PY" -Bu "$strict" 7; exec "$PY" -Bu "$strict" 8;;
    align) exec "$PY" -Bu "$strict" 10;;
    fusion) export PYTHONPATH="$V8/src:$PYTHONPATH"
        exec "$PY" -Bu "$RUN24/fusion.py";;
    solve*) export PYTHONPATH="$W/v94_stance/repo/scripts/smpl_v94_stance:$RUN24/../v23_blue5_hiphi:$V8/src:$PYTHONPATH"
        exec "$PY" -Bu "$RUN24/solve.py";;
    visual) exec "$PY" -Bu "$RUN24/visual.py";;
    scene_*) exec "$PY" -Bu "$RUN24/scene.py";;
    panel_*) export PYTHONPATH="$W/v94_stance/repo/scripts/smpl_v94_stance:$RUN24/../v23_blue5_hiphi:$V8/src:$PYTHONPATH"
        exec "$PY" -Bu "$RUN24/panel24.py";;
    depth) export SMPL_DEPTH_GRAPH=1 SMPL_DEPTH_PACK=1 SMPL_DEPTH_PACKETS=1 SMPL_NATIVE_PACK=1
        exec flock "$X/depth.lock" "$PY" -Bu "$BENCH/bin/depth.py";;
    vidi|hands) export PYTHONPATH="$V8/src:$Z/src:$VENDOR:$K/deps:$PYTHONPATH:$K/deps_ext"
        mkdir -p "$OUT"
        exec flock "$X/vidi.lock" "$PY" -Bu "$RUN24/predict.py";;
    vi) exec "$PY" -Bu "$RUN24/adaptive.py" track;;
    dense) export EGOGARMENT_ORB_SENSOR=imu_stereo EGOGARMENT_ORB_VI_TRANSLATION=midpoint; exec "$PY" -Bu "$RUN24/native.py";;
    *) exit 2;;
esac
