#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for m in bag ordered recurrent expanded; do
  args=()
  case $m in
    bag) args+=(--depth 1 --style bag);;
    ordered) args+=(--depth 1);;
    expanded) args+=(--expanded);;
  esac
  if [[ ! -f reports/train-$m.json ]]; then
    if [[ -f checkpoints/$m.npz ]]; then args+=(--resume); fi
    python train.py --out checkpoints/$m.npz "${args[@]}" --report reports/train-$m.json
  fi
  if [[ ! -f reports/eval-$m.json ]]; then
    python evaluate.py checkpoints/$m.npz --out reports/eval-$m.json
  fi
done
