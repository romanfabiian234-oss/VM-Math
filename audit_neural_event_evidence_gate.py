"""Recheck gate artifacts and localize error types, without fitting or changing thresholds."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
import torch
from torch import nn

from train_neural_event_evidence_gate import learned,metrics,summarize
from train_neural_event_word_alignment import load_linker
from train_value_support_verifier import atom
from verify_neural_event_edge_checkpoints import same
from vm_neural_event_edge_training_data import development_rows


def read(path):
    return json.loads(path.read_text())


def run(a):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    t=process_time()
    evaluation={}
    frozen_rank,rank_info=load_linker(a.weights)
    seed=rank_info["seed"]
    dev=development_rows(700+seed,24)
    unsupported_reason={z["id"]:z.get("null_reason") for z in dev}
    for spelling in (False,True):
        k="renamed" if spelling else "ordinary"
        rows=summarize(frozen_rank,dev,spelling)
        reports={}
        for arm,where in (("structure",a.structure),("withlogits",a.withlogits)):
            g=read(where/"result.json")
            cp=where/"resume.pt";wp=where/"weights.npz"
            if any(sha256(p.read_bytes()).hexdigest()!=g[key] for p,key in
                   ((cp,"checkpoint_sha256"),(wp,"weights_sha256"))):
                raise ValueError("unverified gate proof inputs")
            saved=torch.load(cp,weights_only=True,map_location="cpu")
            width,hidden,_=g["config"]["layers"]
            model=nn.Sequential(nn.Linear(width,hidden),nn.Tanh(),nn.Linear(hidden,1))
            with np.load(wp,allow_pickle=False) as z:
                mean,std=z["mean"],z["std"]
                state={key:torch.from_numpy(z[key].copy()) for key in model.state_dict()}
                assert json.loads(str(z["metadata"]))==saved["contract"]==g["config"]
                assert same(saved["model"], state) and saved["step"]==180
                assert torch.equal(saved["feature_mean"],torch.from_numpy(mean))
                assert torch.equal(saved["feature_std"],torch.from_numpy(std))
                assert len(saved["optimizer"]["state"])==len(state)
            model.load_state_dict(state)
            actual=[dict(x,features=x["features"][4:]) for x in rows] if arm=="structure" else rows
            accept=learned(model,actual,mean,std).astype(np.float64)>=g["thresholds"]["learned_gate"]
            if metrics(rows,accept)!=g["results"][k]["learned_gate"]:
                raise ValueError("frozen audit did not reproduce the evaluation")
            bucket=defaultdict(list)
            for i,z in enumerate(rows):
                bucket[z["family"]].append(i)
                if unsupported_reason[z["id"]]:
                    bucket["unsupported:"+unsupported_reason[z["id"]]].append(i)
            reports[arm]={name:metrics([rows[i] for i in idx],accept[idx]) for name,idx in bucket.items()}
        evaluation[k]=reports
    atom(a.out,dict(gate=True,seed=seed,results=evaluation,cpu_seconds=process_time()-t))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("weights","structure","withlogits","out"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--threads",default=1,choices=(1,),type=int)
    run(p.parse_args())
