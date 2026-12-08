# VM-Math CPU parallel study

Four independent agents prepared different, repeatable workloads:
architecture, training curriculum, data construction and independent
testing. The runner launches the exact same work at 1, 2 or 4 concurrent
local processes with one numerical-library thread each; it does not
launch a paid job, contact a service or count private account usage.
The measured child CPU and RSS are not the agent platform's resource usage.

Use Python with NumPy and CPU PyTorch available. The independent audit
requires the pinned public GSM8K data and extracts the pinned model
files from a local VM-Math checkout:

```sh
export VM_MATH_PYTHON=python3
export VM_MATH_GSM8K=/path/to/gsm8k
bash experiments/cpu_parallel/independent/stage_fixture.sh .
python3 experiments/cpu_parallel/run_trials.py experiments/cpu_parallel /tmp/vm-cpu-run --modes 1 4 2 4 1
python3 experiments/cpu_parallel/run_trials.py experiments/cpu_parallel /tmp/vm-cpu-lpt \
  --modes 2 2 --longest-first-from /tmp/vm-cpu-run/trials.json
```

The data job writes original generated train/held rows into the given
output directory. The pinned model checkout and dataset are never
bundled with new reports. Resource records exclude pre-existing agents'
wall time; startup, I/O and all child execution are included in each
compute trial. A summed process-group RSS sample can double-count
shared mappings. The scripts never use answer labels at model inference;
labels are used for training or checking outputs.
