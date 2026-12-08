"""Diagnostic ablation: same checkpoint, a predeclared relevance penalty on/off."""
import argparse
from hashlib import sha256
import json
from math import atanh
from pathlib import Path

import numpy as np
import torch

from audit_constant_planner_external import evaluate, goal_pairs, load_checkpoint
from audit_neural_plan_execution import arithmetic
from learned_division_selector import Ranker
from learned_gsm_baseline import read
from neural_paired_metrics import paired_changes


def run(a):
    torch.set_num_threads(1)
    core=arithmetic(a.arithmetic)
    division=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        meta=json.loads(str(z["metadata"]))
        if meta["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("arithmetic mismatch")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    groups={"gsm":read(a.gsm,"test"),"goal_pairs":goal_pairs()}
    trials=[]
    for weights in a.weights:
        net,vocab,cfg=load_checkpoint(weights)
        if cfg["support_route"]!="detached":
            raise ValueError("the control already has a learned penalty")
        d={}
        for name,rows in groups.items():
            tests=[]
            indices=[]
            cache={}
            for coefficient in (0.,.30):
                net.support_route="linked" if coefficient else "detached"
                with torch.no_grad():
                    net.support_gain.fill_(atanh(coefficient/2.))
                r=evaluate(weights,rows,core,division,loaded=(net,vocab,cfg),pairs=name=="goal_pairs",
                           with_indices=True,offline=False,batch_size=80,arith_cache=cache)
                indices.append(r.pop("verified_indices")["neural"])
                tests.append(dict(coefficient=coefficient,counters=r["counters"]))
            d[name]=dict(trials=tests,changes=paired_changes(*indices))
        trials.append(dict(seed=cfg["seed"],weights_sha256=sha256(weights.read_bytes()).hexdigest(),panels=d))
    return trials


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("weights",type=Path,nargs=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2))
