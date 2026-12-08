"""Audit joint action rank without adding symbolic execution or tuning the test."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
import torch

from learned_trace_planner import Planner,batch,split
from neural_planner_diagnostic import pass_with_prefix


@torch.no_grad()
def measure(net,rows,mode):
    rec=Counter()
    for ids in np.array_split(np.arange(len(rows)),(len(rows)+63)//64):
        tok,s,v,op,l,r=batch(rows,ids)
        a,x,y=pass_with_prefix(net,tok,s,v,op,l,r,mode,scores=True)
        # Top-k for the trained, factorized categorical distribution;
        # the explicit stop action is ranked separately.
        n=op.shape[1]
        okay=op>=0
        todo=(op>=0)&(op<4)
        rank=torch.zeros_like(op)
        for j in range(n):
            rows_here=todo[:,j]
            if not bool(rows_here.any()):
                continue
            g=op[rows_here,j]
            p,q=x[rows_here,j],y[rows_here,j]
            left,right=l[rows_here,j],r[rows_here,j]
            joint=p[:,:,None]+q[:,None,:]
            truth=left[:,:,None]&right[:,None,:]
            comm=((g==0)|(g==2))[:,None,None]
            truth|=comm&truth.transpose(-1,-2).clone()
            logits=a[rows_here,j,:4]
            target=(joint.masked_fill(~truth,-float("inf")).flatten(1).max(1).values
                    +logits.gather(1,g[:,None]).squeeze(1))
            # Feasibility masks only remove invisible operand indices.
            active=(p>-9999)[:,:,None]&(q>-9999)[:,None,:]
            score=joint[:,None]+logits[:,:,None,None]
            better=(score>target[:,None,None,None])&active[:,None]
            tied=(score==target[:,None,None,None])&active[:,None]
            # Conservative rank: all ties precede the first valid answer.
            rank[rows_here,j]=better.sum((1,2,3))+tied.sum((1,2,3))
        rec.update(actions=int(todo.sum()),rows=len(ids))
        correct_stop=(a.argmax(-1)==4)|(op!=4)
        for k in (1,3,10,25,100):
            good=(rank<=k)
            rec[f"actions_top{k}"]+=int((good&todo).sum())
            rec[f"all_moves_top{k}_and_stop"]+=int(((good|(~todo))&(correct_stop|(~okay))).all(-1).sum())
    return rec


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("weights",type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    begin=time.process_time()
    vocab,sets,_=split(args.data)
    with np.load(args.weights,allow_pickle=False) as w:
        e=Planner(len(vocab))
        e.load_state_dict({k:torch.from_numpy(w[k].copy()) for k in w.files if k!="vocab"})
    e.eval()
    r={m:measure(e,sets["structural_holdout"],m) for m in ("free","all")}
    print(json.dumps(dict(modes=r,cpu_seconds=time.process_time()-begin),indent=2))
