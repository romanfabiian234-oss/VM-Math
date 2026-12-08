#!/bin/sh
set -eu
[ "$#" = 1 ] || { echo 'usage: run.sh OUTPUT_DIR' >&2; exit 2; }
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$1"
OUT=$(CDPATH= cd -- "$1" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$HERE/pinned"
exec "${VM_MATH_PYTHON:-python3}" "$HERE/audit.py" "$OUT"
