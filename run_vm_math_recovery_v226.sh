#!/usr/bin/env bash
# New ledger after cloud workspace recovery; never replay the historical V111 manifest.
set -euo pipefail
cd "$(dirname "$0")"
state=../vm-math-neural-state/recovery-v226
inbox=experiments/recovery-ready
py="${VM_MATH_PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
if [[ "${1:-}" == --dispatch-current ]]; then
  [[ $# -eq 1 && -s "$state/current-lineage.json" && -s "$state/deadline.json" && -s "$state/queue.json" ]]
  "$py" - "$state/current-lineage.json" <<'LINEAGE'
import json,sys
from pathlib import Path
data=json.loads(Path(sys.argv[1]).read_text())
assert data["qualifier"]=="v371-bounded-pass" and data["historical_ledger"]=="unavailable_not_replayed"
LINEAGE
  exec 9>"$state/wrapper.lock"
  if ! flock -n 9; then printf '%s\n' '{"status":"already_running"}'; exit 0; fi
  # The guard uses the owner's deadline rather than imposing a second 10-minute cutoff.
  start_window="$("$py" - "$state/deadline.json" <<'WINDOW'
import json,sys,time
from datetime import datetime
d=json.load(open(sys.argv[1],encoding="utf-8"))
remaining=datetime.fromisoformat(d["finish_by"]).timestamp()-d["report_reserve_seconds"]-time.time()
print(max(0,int(remaining)))
WINDOW
)"
  if [[ "$start_window" == 0 ]]; then
    printf '%s\n' '{"status":"deadline_reserve_no_launch"}'
    exit 0
  fi
  frontier_args=()
  if [[ -s "$state/frontier-current.json" ]]; then
    frontier_args=(--frontier "$state/frontier-current.json")
  fi
  # Resume the single existing queue engine and canonical state. Never replay
  # historical ready proposals from the closed experimental window.
  "$py" experiment_queue.py experiments/vm-math-recovery-v226.json --state "$state" \
    --inbox "$state/ready-current" --allowlist "$state/approved-scripts.json" "${frontier_args[@]}" \
    --ordinary-group --enforce-rss --max-heavy 2 --start-window-s "$start_window" \
    --reserve-mib 1536 --disk-reserve-mib 192 |
    tee "$state/events-$(date -u +%Y%m%dT%H%M%S)-$$.jsonl"
  # A measurement error must never discard the actual event journal.
  if [[ -f measure_vm_math_runtime.py ]]; then
    runtime_tmp="$state/.runtime-$(date -u +%Y%m%dT%H%M%S)-$$.json"
    if "$py" measure_vm_math_runtime.py --state "$state" --at "$(date +%s.%N)" --out "$runtime_tmp"; then
      mv -f "$runtime_tmp" "$state/runtime.latest.json"
    else
      printf '%s\n' 'runtime rollup unavailable; keep event journals' >&2
    fi
  fi
  exit
fi
# A remounted workspace may have tracked proposal packets but no observed local history.
# In that case stop, rather than treating absent state as a new queue and rerunning them.
if [[ ! -s "$state/deadline.json" || ! -s "$state/queue.json" ]]; then
  printf '%s\n' '{"status":"missing_recovery_ledger","action":"stop_without_replay"}' >&2
  exit 3
fi
case "${1:-}" in
 --inspect) exec "$py" experiment_queue.py --state "$state" --inspect;;
 --submit) [[ $# -eq 2 ]]; "$py" research_inbox.py "$2" "$inbox";;
 "") ;;
 *) exit 2;;
esac
mkdir -p "$state" "$inbox"
exec 9>"$state/wrapper.lock"
if ! flock -w 12 9; then
 printf '%s\n' '{"status":"already_running","scope":"recovered_vm_math"}'; exit 0
fi
"$py" experiment_queue.py experiments/vm-math-recovery-v226.json --state "$state" --inbox "$inbox" \
 --max-heavy 2 --start-window-s "$start_window" --reserve-mib 1536 --disk-reserve-mib 192 |
 tee "$state/events-$(date -u +%Y%m%dT%H%M%S)-$$.jsonl"
