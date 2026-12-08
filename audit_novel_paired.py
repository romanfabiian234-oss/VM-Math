"""Evaluate fully held wording and scenes without training or threshold fitting."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from audit_constant_planner_external import evaluate
from audit_neural_plan_execution import arithmetic
from learned_division_selector import Ranker

PIN="ca2a205162dcd7dc301bb0e6a8185f2a77c7dc34cc7720f64d5c314ef5b0561a"


def novel_rows(path):
    data=path.read_bytes()
    if sha256(data).hexdigest()!=PIN:
        raise ValueError("novel panel is not the sealed reference")
    groups={}
    for line in data.splitlines():
        r=json.loads(line)
        if len(r["queries"])!=2:
            raise ValueError("one pair expected per row")
        groups.setdefault(r["family"],[]).extend(dict(question=q["question"],answer=q["answer"]) for q in r["queries"])
    if len(groups)!=4 or any(len(x)!=200 for x in groups.values()):
        raise ValueError("panel balance changed")
    return groups


def run(a):
    torch.set_num_threads(a.threads)
    groups=novel_rows(a.pairs)
    core=arithmetic(a.arithmetic)
    division=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong arithmetic pair")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    out={}
    for w in a.weights:
        out[w.parent.name+"_"+w.name]={
            k:evaluate(w,group,core,division,offline=False,pairs=True,batch_size=80)["counters"]["neural"]
            for k,group in groups.items()}
    return dict(results=out,novel_sha256=PIN,questions=800,pairs=400)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("pairs",type=Path)
    p.add_argument("weights",type=Path,nargs="+")
    p.add_argument("--threads",type=int,choices=(1,2,3),default=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2))
