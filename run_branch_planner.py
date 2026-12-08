"""Explicit opt-in neural VM-Math first-branch runner, not the default model."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from audit_neural_plan_execution import arithmetic
from batched_neural_math import replay_all
from branch_fast_features import measured_proposals
from learned_division_selector import Ranker
from neural_first_branch import CORE,encode_examples


def payload(path):
    return sha256(path.read_bytes()).hexdigest()


def run(a,question):
    torch.set_num_threads(a.threads)
    core=arithmetic(a.arithmetic)
    division=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        d=json.loads(str(z["metadata"]))
        if d["base_sha256"]!=payload(a.arithmetic):
            raise ValueError("arithmetics and division weights must match")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    base=payload(a.weights)
    model,vocab,cfg=load_checkpoint(a.weights)
    from fractions import Fraction
    const=[Fraction(x) for x in cfg["constants"]]
    with np.load(a.selector,allow_pickle=False) as z:
        meta=json.loads(str(z["metadata"]))
        if meta["base_sha256"]!=base or meta["seed"]!=cfg["seed"]:
            raise ValueError("selector and original weights must match")
        n,w,b=(z["learned."+k].copy() for k in ("normalizer","weight","bias"))
        margin=float(np.log(meta["selector_probability"]/(1-meta["selector_probability"])))
    gate=None
    if a.budget!="all":
        if a.gate is None:
            raise ValueError("budgeted mode requires gate weights")
        with np.load(a.gate,allow_pickle=False) as z:
            meta=json.loads(str(z["metadata"]))
            if meta["base_sha256"]!=base or meta["selector_sha256"]!=payload(a.selector):
                raise ValueError("gate and selector checkpoints must match")
            mean,scale,coef,bias=(z[k].copy() for k in ("mean","scale","weight","bias"))
            threshold=meta["thresholds"][a.budget]
        def gate(x):
            return ((x-mean)/scale)@coef+bias>=threshold
    packed,_=encode_examples([{"question":question}],vocab)
    if not packed:
        return dict(status="input_out_of_scope",answer=None)
    _,row,values=packed[0]
    g,x,f,y,_,tried=measured_proposals(model,[row],gate,shared=True)
    choose=bool(tried[0] and ((y[0]-f[0])/n)@w+b>margin)
    program=x if choose else g
    status,answer=replay_all(program,[values],const,CORE,core,division)[0]
    return dict(status=status,answer=None if answer is None else str(answer),
                evaluated_alternative=bool(tried[0]),selected_alternative=choose,budget=a.budget)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--selector",type=Path,required=True)
    p.add_argument("--gate",type=Path)
    p.add_argument("--budget",choices=("all","25","50"),default="25")
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("--threads",type=int,choices=(1,2,3),default=1)
    a=p.parse_args()
    question=sys.stdin.read(16001).strip()
    if not 1<=len(question)<=16000:
        p.error("provide one bounded question on standard input")
    print(json.dumps(run(a,question),ensure_ascii=False))
