"""Recover a finished fit from an earlier output-directory spelling, without refitting."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
from time import process_time

import torch

from portable_optimizer import public_model
from verify_neural_event_edge_checkpoints import same
from train_value_support_verifier import atom


def adopt(source,out,seed,arm,threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    c=process_time()
    r=json.loads((source/"result.json").read_bytes())
    saved=source/"resume.pt"
    w=source/"weights.npz"
    a=torch.load(saved,map_location="cpu",weights_only=True)
    b,contract=public_model(w)
    if (r["config"]["seed"]!=seed or r["config"]["arm"]!=arm or a["step"]!=r["steps"]
            or r["steps"]!=450 or not same(a["model"],b) or not same(a["contract"],contract)
            or not same(a["history"],r["history"]) or contract!=r["config"]
            or sha256(w.read_bytes()).hexdigest()!=r["weights_sha256"]):
        raise ValueError("cannot recover unverified earlier fit")
    out.parent.mkdir(parents=True,exist_ok=True)
    for path in (saved,w):
        dest=out.parent/path.name
        if dest.exists():
            raise FileExistsError(dest)
        scratch=dest.with_suffix(".copy")
        shutil.copyfile(path,scratch)
        if sha256(path.read_bytes()).digest()!=sha256(scratch.read_bytes()).digest():
            raise ValueError("completed fit copy differs")
        scratch.replace(dest)
    r["training_cpu_seconds"]=r["cpu_seconds"]
    r["cpu_seconds"]=process_time()-c
    r["adoption"]=dict(copied=True,weights_verified=True,optimizer_deferred_to_round_trip=True,
                       reason="scheduler expected a JSON file but the trainer accepted an output directory")
    atom(out,r)
    print(json.dumps({"seed":seed,"arm":arm,"training_cpu_seconds":r["training_cpu_seconds"],
                      "adoption_cpu_seconds":r["cpu_seconds"]}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","out"):p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--seed",required=True,type=int,choices=(37,83))
    p.add_argument("--arm",required=True,choices=("linked","detached"))
    p.add_argument("--threads",default=1,type=int,choices=(1,))
    a=p.parse_args()
    adopt(a.source,a.out,a.seed,a.arm,a.threads)
