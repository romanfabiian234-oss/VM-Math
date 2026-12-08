"""Exploratory oracle-path rank evidence for an already scored frozen policy."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import torch

from neural_register_goal_runtime import validate_row,independent_replay
from train_neural_register_goal import load_policy,score_policy
from train_value_support_verifier import atom


def run(a):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    c=process_time()
    raw=a.fixture.read_bytes()
    if sha256(raw).hexdigest()!=a.fixture_sha:raise ValueError("held diagnostic source changed")
    r=json.loads(raw)["rows"]
    m,meta=load_policy(a.weights)
    assert meta["seed"]==a.seed
    z=Counter()
    for row in r:
        if row.get("expected")!="reachable":continue
        initial,menu,goal,cap=validate_row(row)
        trace=independent_replay(initial,menu,row["witness"],goal,cap)
        if trace is None:raise ValueError("offline witness differs")
        steps=tuple(row["witness"])+(len(menu),)
        for i,(st,actual) in enumerate(zip(trace,steps,strict=True)):
            s=score_policy(m,st,menu,goal)
            order=sorted(range(len(s)),key=lambda j:(-s[j],j))
            ks=set(row["optimal_first_candidates"]) if i==0 else {actual}
            x=dict(n=1,root=i==0,terminal=i==len(trace)-1,correct=order[0] in ks,
                   root_top1=i==0 and order[0] in ks,root_top3=i==0 and bool(set(order[:3])&ks),
                   root_top8=i==0 and bool(set(order[:8])&ks),
                   goal_stop_top1=i==len(trace)-1 and order[0]==len(menu),
                   goal_stop_top3=i==len(trace)-1 and len(menu) in order[:3],
                   early_stop_top1=i<len(trace)-1 and order[0]==len(menu))
            z.update(x)
    atom(a.out,dict(results=z,config=meta,gate=True,cpu_seconds=process_time()-c,
                    caveat="External witness supplied only for exploratory lag diagnostics; not model performance."))
    print(json.dumps(z))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("fixture","weights","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--fixture-sha",required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    run(p.parse_args())
