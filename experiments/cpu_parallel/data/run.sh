#!/bin/sh
set -eu
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python3 "$(dirname "$0")/generate.py" "$1"
