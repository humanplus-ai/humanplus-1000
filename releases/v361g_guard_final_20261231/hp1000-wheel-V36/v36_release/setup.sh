#!/usr/bin/env bash
set -euo pipefail
umask 077
model=$(realpath -e -- "${1:?Pass the path of the licensed male SMPL-H ZIP}")
cd -- "$(dirname -- "$0")/../v29_gait/v27_source_20261229"
"${GAIT_PYTHON:-python}" -B - "$model" <<'PY'
import hashlib
import sys
import zipfile

with zipfile.ZipFile(sys.argv[1]) as archive:
    if hashlib.sha256(archive.read('male/model.npz')).hexdigest() != 'be42bff1ff0589cf0467893bcfbbeb3f9b533ba151031c8cdfb64ca1dcb34947':
        raise SystemExit('Unexpected male/model.npz')
PY
if [[ -e support/model.zip || -L support/model.zip ]]; then
    [[ support/model.zip -ef "$model" ]] || { echo 'Different model already configured' >&2; exit 1; }
else
    ln -s -- "$model" support/model.zip
fi
if [[ ! -s v23_blue5_hiphi/regions.so ]]; then
    binary=$(mktemp v23_blue5_hiphi/.regions.XXXXXX)
    trap 'rm -f -- "$binary"' EXIT
    "${CXX:-g++}" -std=c++17 -O3 -fopenmp -fPIC -shared -Isupport/raw5/v94_stance/repo/scripts/smpl_v82_pair v23_blue5_hiphi/regions.cpp -o "$binary"
    mv -nT -- "$binary" v23_blue5_hiphi/regions.so
fi
"${GAIT_PYTHON:-python}" -B -c 'import ctypes; ctypes.CDLL("v23_blue5_hiphi/regions.so")'
