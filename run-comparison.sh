#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
runtime=${1:?llama-server path}
weight=${2:?GGUF path}
label=${3:?model label}
out=${4:?output JSON}
shift 4
port=19247
[[ ! -e "$out" ]] || { echo "Existing result: $out"; exit 2; }
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Use an ephemeral local-only endpoint and stop its exact PID on exit.
start_ts=$(date +%s)
"$runtime" -m "$weight" --host 127.0.0.1 --port "$port" -c 1024 -t 3 -np 1 > "$out.serverlog" 2>&1 &
server_pid=$!
cleanup() {
  {
    printf 'wall_elapsed_s=%s\n' "$(( $(date +%s) - start_ts ))"
    grep -E '^Vm(HWM|RSS):' "/proc/$server_pid/status" || :
    awk '{print "user_clock_ticks=" $14 "\nsystem_clock_ticks=" $15}' "/proc/$server_pid/stat" || :
    printf 'clock_ticks_per_second=%s\n' "$(getconf CLK_TCK)"
  } > "$out.runtime"
  kill "$server_pid" 2>/dev/null || :
  wait "$server_pid" 2>/dev/null || :
}
trap cleanup EXIT
for ((i=0;i<30;i++)); do
  if curl -fsS "http://127.0.0.1:$port/health" > /dev/null 2>&1; then break; fi
  if ! kill -0 "$server_pid" 2>/dev/null; then tail -25 "$out.serverlog"; exit 1; fi
  sleep 1
done
curl -fsS "http://127.0.0.1:$port/health" >/dev/null
python compare_local.py --port "$port" --label "$label" --out "$out" "$@"
