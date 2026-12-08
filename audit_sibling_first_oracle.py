"""Offline intervention: hold the first action fixed to separate the later failures."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from audit_aggregate_width import Deny
from audit_constant_planner_external import load_checkpoint
from audit_neural_plan_execution import arithmetic
from audit_quantity_role import load as role_panel
from audit_rationale_blind import data_for
from audit_relation_pairs import both,load as op_panel
from audit_stop_attribution import first_departure,matches
from batched_neural_math import replay_all
from learned_division_selector import Ranker
from learned_trace_planner import LIMIT
from neural_first_branch import pack
from train_constant_planner import CORE,batch


def breakdown(net,vocab,rows,core,div,constants):
    parsed=data_for(vocab,rows)
    x,p,m,*_=batch([(t,h,[]) for t,h,_ in parsed],np.arange(len(parsed)))
    native=pack(*net(x,p,m,LIMIT))
    g=torch.tensor([r["plan"][0] for r in rows])
    conditioned=pack(*net(x,p,m,LIMIT,first_action=g))
    forced=[[(int(g[i,0]),int(g[i,1]),int(g[i,2])),*z[1:]] for i,z in enumerate(conditioned)]
    truth=[Fraction(r["answer"][5:]) for r in rows]
    nums=[r["visible"] for r in rows]
    n1=replay_all(native,nums,constants,CORE,core,div)
    n2=replay_all(forced,nums,constants,CORE,core,div)
    both_idxs=[set(i for i,((status,value),target) in enumerate(zip(r,truth,strict=True))
                   if status=="finished" and value==target) for r in (n1,n2)]
    fixed=[i for i,n in enumerate(native) if not matches(n[0],parsed[i][2][0])]
    at={}
    for i in fixed:
        _,key=first_departure(forced[i],parsed[i][2])
        at[i]=key
    oracle_row_counts=Counter((len(parsed[i][2]),at[i]) for i in fixed)
    return dict(rows=len(rows),native_correct=len(both_idxs[0]),oracle_correct=len(both_idxs[1]),
                native_answer_pairs=both(both_idxs[0],len(rows)),oracle_answer_pairs=both(both_idxs[1],len(rows)),
                first_repaired_rows=len(fixed),first_repaired_now_correct=sum(i in both_idxs[1] for i in fixed),
                first_repaired_next_departure=dict(Counter(at.values())),
                first_repaired_by_reference_length={f"{k[0]}:{k[1]}":n for k,n in oracle_row_counts.items()})


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    role,_=role_panel(Path("data/role-grounding-pairs.json"),Deny(()))
    op=op_panel(Path("data/neurally_sealed_relations.json"),Deny(()))
    core=arithmetic(a.arithmetic);div=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong oracle diagnostic arithmetic companion")
        div.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    scores={}
    for w,arm in zip(a.weights,("ordinary","contrast"),strict=True):
        net,v,c=load_checkpoint(w)
        if c.get("sibling_goal_training")!=arm or c["seed"]!=a.seed:raise ValueError("unexpected oracle diagnostic arm")
        constants=[Fraction(x) for x in c["constants"]]
        scores[arm]=dict(sha256=sha256(w.read_bytes()).hexdigest(),role=breakdown(net,v,role,core,div,constants),
                         operation=breakdown(net,v,op,core,div,constants))
    return dict(seed=a.seed,results=scores,scope="oracle intervention, not available to ordinary generation or acceptance gate")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("weights",type=Path,nargs=2)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
