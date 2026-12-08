"""Kill a genuine training process after its atomic save and restart it."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
import signal
import subprocess
import sys
from time import perf_counter, process_time

import numpy as np
import torch

from verify_neural_event_edge_checkpoints import same


def run(a):
    t, c = perf_counter(), process_time()
    torch.set_num_threads(1)
    source = torch.load(a.reference / "resume.pt", map_location="cpu", weights_only=True)
    contract = source["contract"]
    if (contract.get("seed") != a.seed or source.get("step") != 1000
            or not contract.get("exclude_shell")):
        raise ValueError("reference is not continuous seed-matched interior-only training")
    scratch = a.out.parent / "restarted"
    if scratch.exists():
        raise FileExistsError(scratch)
    scratch.mkdir(parents=True)
    w0 = perf_counter()
    argv = [sys.executable, "train_neural_hidden_rule_ordinal_atoms.py",
            "--seed", str(a.seed), "--steps", "1000", "--exclude-shell", "--out", str(scratch), "--threads", str(a.threads)]
    with (scratch / "pre-stop.stderr").open("w") as diagnostics:
        p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=diagnostics, text=True, bufsize=1)
        try:
            assert p.stdout is not None
            for line in p.stdout:
                try:
                    checkpoint = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if checkpoint.get("step") == 100:
                    p.send_signal(signal.SIGTERM)
                    break
            else:
                raise RuntimeError("training did not emit the first completed checkpoint")
            status = p.wait(timeout=12)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
    if status != -signal.SIGTERM:
        raise RuntimeError(f"training did not terminate by SIGTERM: {status}")
    before = torch.load(scratch / "resume.pt", map_location="cpu", weights_only=True)
    if not 100 <= before["step"] < 1000 or before["contract"] != contract:
        raise RuntimeError("no usable checkpoint before interruption")
    stopped = perf_counter()
    with (scratch / "restart.stdout").open("w") as log, (scratch / "restart.stderr").open("w") as diagnostics:
        q = subprocess.run([*argv, "--resume"], stdout=log, stderr=diagnostics, timeout=70)
    if q.returncode:
        raise RuntimeError(f"resume failed: exit {q.returncode}")
    now = torch.load(scratch / "resume.pt", map_location="cpu", weights_only=True)
    outcome = json.loads((scratch / "result.json").read_text())
    trace = lambda history: [{k: v for k, v in r.items() if k not in
                             ("segment_cpu", "segment_wall")} for r in history]
    same_stats = trace(source["history"]) == trace(now["history"])
    with np.load(a.reference / "weights.npz", allow_pickle=False) as x, np.load(
            scratch / "weights.npz", allow_pickle=False) as y:
        same_export = set(x.files) == set(y.files) and all(
            x[f].dtype == y[f].dtype and np.array_equal(x[f],y[f]) for f in x.files)
    verified = all((source["step"] == now["step"], outcome["starting_step"] == before["step"],
                    same(source["model"], now["model"]), same(source["optimizer"], now["optimizer"]),
                    same_stats, same_export, source["contract"] == now["contract"]))
    details = dict(seed=a.seed, terminated_by_signal=int(-status), verified_checkpoint_step=before["step"],
                   restarted_from=outcome["starting_step"], final_step=now["step"],
                   exact_optimizer_and_tensors=verified, training_history_equal_ignoring_clocks=same_stats,
                   portable_export_equal=same_export, matched_reference_weights_sha256=sha256(
                       (a.reference / "weights.npz").read_bytes()).hexdigest(),
                   resumed_weights_sha256=sha256((scratch / "weights.npz").read_bytes()).hexdigest(),
                   pre_stop_elapsed_seconds=stopped-w0, total_wall_seconds=perf_counter()-t,
                   resumed_training_cpu_seconds_including_first_checkpoint=outcome["cpu_seconds"])
    z=dict(results=details,gate=verified,cpu_seconds=process_time()-c,
           child_cpu_seconds_separate=outcome["cpu_seconds"])
    a.out.write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps(z,allow_nan=False))
    if not verified:
        raise SystemExit(1)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",required=True,type=int,choices=(37,83))
    p.add_argument("--reference",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    run(p.parse_args())
