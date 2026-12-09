#!/usr/bin/env bash
# Start or recover a single active VM-Math batch. Idle scheduling is external.
set -euo pipefail
cd "$(dirname "$0")"
state=../vm-math-neural-state/autonomy-v111
legacy=../vm-math-neural-state/paired-lease
python="${VM_MATH_PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
inbox=experiments/research-ready
if [[ "${1:-}" == "--submit" ]]; then
  [[ $# -eq 2 ]] || exit 2
  "$python" research_inbox.py "$2" "$inbox"
fi
if [[ "${1:-}" == "--inspect" ]]; then
  exec "$python" experiment_queue.py --state "$state" --inspect
fi
mkdir -p "$state" "$legacy"
exec 9>"$legacy/owner.lock"
# A submit racing the final queue scan gives the outgoing coordinator time
# to release the lease. If it is still busy, it will observe the packet.
args=(-n)
if [[ "${1:-}" == "--submit" ]]; then args=(-w 12); fi
if ! flock "${args[@]}" 9; then
  printf '%s\n' '{"status":"already_running","scope":"existing_vm_math_worker"}'
  exit 0
fi
# Use a directory outside the repository to keep private telemetry off GitHub.
suffix="$(date -u +%Y%m%dT%H%M%SZ)-$$"
"$python" experiment_queue.py experiments/vm-math-autonomous-queue.json --state "$state" --inbox "$inbox" --frontier experiments/vm-math-research-frontier.json --max-heavy 2 \
  --start-window-s 600 --reserve-mib 1536 --disk-reserve-mib 192 | tee "$state/events-$suffix.jsonl"
