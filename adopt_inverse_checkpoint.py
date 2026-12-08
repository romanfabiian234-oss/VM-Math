"""Repair reporting contract after a successful fit, without restarting training."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
from time import process_time

import torch

from materialize_value_research_artifacts import same_tensors
from train_value_support_verifier import atom
from vm_inverse_policy import load_policy


def adopt(a):
    start=process_time()
    raw=json.loads((a.source/"result.json").read_text())
    ck=torch.load(a.source/"resume.pt",weights_only=True,map_location="cpu")
    wp=a.source/"weights.npz"
    model,meta=load_policy(wp)
    if (ck["step"]!=raw["steps"] or raw["steps"]!=meta["steps"] or
            meta!=raw["config"] or not same_tensors(ck["contract"],meta) or
            not same_tensors(ck["model"],model.state_dict()) or
            not same_tensors(ck["history"],raw["history"]) or
            sha256(wp.read_bytes()).hexdigest()!=raw["weights_sha256"]):
        raise ValueError("training result or durable tensors differ")
    a.out.mkdir(parents=True,exist_ok=True)
    for name in ("weights.npz","resume.pt"):
        temp=(a.out/name).with_suffix(".adopting")
        shutil.copyfile(a.source/name,temp)
        temp.replace(a.out/name)
    record=dict(raw)
    record["fit_cpu_seconds"]=raw["cpu_seconds"]
    record["cpu_seconds"]=process_time()-start
    record["results"]={ "training":raw["history"][-1],
        "recovery":"validated pre-existing successful run after missing result contract key",
        "checkpoint_matches":True}
    atom(a.out/"result.json",record)
    print(json.dumps({"seed":meta["seed"],"arm":meta["arm"],"step":meta["steps"],
                      "fit_cpu_seconds":record["fit_cpu_seconds"],"adoption_cpu_seconds":record["cpu_seconds"]}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=1)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);adopt(a)
