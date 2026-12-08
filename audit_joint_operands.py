"""Inspect free-running operator, ordered binding, equivalent binding and STOP."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from train_constant_planner import batch,prepare


def selected(candidates,index):
    return candidates.gather(-1,index[...,None]).squeeze(-1)


def score(a,b,c,op,l,r):
    used=(op>=0)&(op<4)
    stop=op==4
    operation=a==op
    sent=a==4
    policy=sent==stop
    both=selected(l,b)&selected(r,c)
    swapped=selected(l,c)&selected(r,b)
    equivalent=both|(((op==0)|(op==2))&swapped)
    true=(op!=-100)
    early=(sent&used).any(-1)
    return dict(tasks=len(op),actions=int(used.sum()),correct_operation=int((operation&used).sum()),
                correct_both=int((both&used).sum()), equivalent_both=int((equivalent&used).sum()),
                ordered_actions=int((operation&both&used).sum()),
                equivalent_actions=int((operation&equivalent&used).sum()),
                correct_stop_action=int((stop&sent).sum()),
                stop_at_correct_position=int((policy|~true).all(-1).sum()),
                stops_early=int(early.sum()),
                whole_ordered=int(((used&operation&both)|(stop&sent)|~true).all(-1).sum()),
                whole_equivalent=int(((used&operation&equivalent)|(stop&sent)|~true).all(-1).sum()))


@torch.no_grad()
def run(data,weights,*,oracle_length=False):
    vocab,_,panels=prepare(data)
    rows=panels["enhanced"]["held"]
    result=[]
    for p in weights:
        net,v,cfg=load_checkpoint(p)
        if v!=vocab or cfg["arm"]!="enhanced":
            raise ValueError("input contract differs")
        all_counts=Counter()
        candidate_counts=Counter()
        length_counts=Counter()
        oracle=Counter()
        by_move=[Counter() for _ in range(4)]
        for part in np.array_split(np.arange(len(rows)),(len(rows)+47)//48):
            x,pos,mask,op,l,r=batch(rows,part)
            is_joint="joint_operands" in cfg
            if "stop_hazard" in cfg:
                output=net(x,pos,mask,op.shape[1],with_joint=True,with_length=True)
                gold_length=((op>=0)&(op<4)).sum(-1)
                predicted_length=output[4].argmax(-1)
                length_counts.update(correct=int((predicted_length==gold_length).sum()),n=len(op),
                                     absolute_length_error=int((predicted_length-gold_length).abs().sum()))
            elif is_joint:
                output=net(x,pos,mask,op.shape[1],with_joint=True)
            else:
                output=net(x,pos,mask,op.shape[1])
            a,b,c=(z.argmax(-1) for z in output[:3])
            all_counts.update(score(a,b,c,op,l,r))
            if is_joint and oracle_length and "triplets" not in cfg:
                # Diagnostic only: score the hypothetical model with known
                # plan length while leaving operations and operands unassisted.
                _,pool,actual=net.encode(x,pos,mask)
                gold_length=((op>=0)&(op<4)).sum(-1)
                cols=torch.arange(op.shape[1],device=op.device)
                bias=torch.where(cols[None,:]==gold_length[:,None],1000.,-1000.)
                forced=net.rollout(pool,actual,mask,op.shape[1],stop_bias=bias)
                oa,ob,oc=(z.argmax(-1) for z in forced)
                oracle.update(score(oa,ob,oc,op,l,r))
            if is_joint:
                used=(op>=0)&(op<4)
                cross=output[3][used].flatten(1)
                left,right=l[used],r[used]
                truth=left[:,:,None]&right[:,None,:]
                comm=((op[used]==0)|(op[used]==2))[:,None,None]
                truth=(truth|(comm&truth.transpose(-1,-2))).flatten(1)
                top=cross.topk(5,dim=-1).indices
                gold=truth.gather(-1,top)
                n=int(used.sum())
                permits=a[used]==op[used]
                decoded=b[used]*output[3].shape[-1]+c[used]
                picked=truth.gather(-1,decoded[:,None]).squeeze(-1)
                candidate_counts.update(actions=n,top1=int(picked.sum()),
                                         top5=int(gold.any(-1).sum()),
                                         top5_with_operation=int((gold.any(-1)&permits).sum()))
            strict=selected(l,b)&selected(r,c)
            equivalent=strict|(((op==0)|(op==2))&selected(l,c)&selected(r,b))
            for j,m in enumerate(by_move):
                used=op==j
                m.update(actions=int(used.sum()),verb=int((used&(a==op)).sum()),
                         ordered=int((used&(a==op)&strict).sum()),
                         equivalent=int((used&(a==op)&equivalent).sum()))
        result.append(dict(weights_sha256=sha256(p.read_bytes()).hexdigest(),
                           config=cfg,total=all_counts,joint_candidates=(candidate_counts if candidate_counts else None),
                           length_aux=(length_counts if length_counts else None),
                           forced_gold_length_not_inference=(oracle if oracle else None),by_move=dict(zip(
                               ("add","subtract","multiply","divide"),by_move,strict=True))))
    return dict(panel="GSM8K train, original held plan structures; no gold prefix",results=result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("weights",type=Path,nargs="+")
    p.add_argument("--oracle-length",action="store_true")
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    print(json.dumps(run(a.data,a.weights,oracle_length=a.oracle_length),indent=2))
