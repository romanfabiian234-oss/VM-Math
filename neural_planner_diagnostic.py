"""Separate grounding errors from dependence on previous predicted actions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from learned_trace_planner import Planner,batch,split


def pass_with_prefix(net,tok,positions,valid,op,left,right,mode,*,scores=False):
    states,_=net.enc(net.emb(tok))
    mask=(tok!=0).unsqueeze(-1)
    h=net.initial((states*mask).sum(1)/mask.sum(1))
    b=torch.arange(len(tok))[:,None]
    bank=states[b,positions]
    result=[]
    for j in range(op.shape[1]):
        opscores=net.op(h)
        leftscores=torch.einsum("bd,bkd->bk",net.left(h),bank).masked_fill(~valid,-1e4)
        rightscores=torch.einsum("bd,bkd->bk",net.right(h),bank).masked_fill(~valid,-1e4)
        a,q,s=(v.argmax(-1) for v in (opscores,leftscores,rightscores))
        jpad=op.shape[1]-j
        result.append((opscores,F.pad(leftscores,(0,jpad),value=-1e4),
                       F.pad(rightscores,(0,jpad),value=-1e4)) if scores else (a,q,s))
        arity=bank.shape[1]
        o=F.one_hot(a,5).float()
        l=F.one_hot(q,arity).float()
        r=F.one_hot(s,arity).float()
        applicable=((op[:,j]>=0)&(op[:,j]<4))[:,None]
        if mode in ("all","operation"):
            o=torch.where(applicable,F.one_hot(op[:,j].clamp(0,4),5).float(),o)
        if mode in ("all","positions"):
            l0=left[:,j,:arity].float()
            r0=right[:,j,:arity].float()
            l=torch.where(applicable,l0/l0.sum(-1,keepdim=True).clamp(min=1),l)
            r=torch.where(applicable,r0/r0.sum(-1,keepdim=True).clamp(min=1),r)
        lv=torch.einsum("bk,bkd->bd",l,bank)
        rv=torch.einsum("bk,bkd->bd",r,bank)
        vec=net.mix(torch.cat((lv,rv,o),-1))
        h=net.update(vec,h)
        bank=torch.cat((bank,vec[:,None]),1)
        valid=F.pad(valid,(0,1),value=True)
    return tuple(torch.stack(x,1) for x in zip(*result))


@torch.no_grad()
def measure(net,rows,mode,chunk=64):
    totals=Counter()
    by_position={}
    for bi in np.array_split(np.arange(len(rows)),(len(rows)+chunk-1)//chunk):
        tok,idx,show,ops,left,right=batch(rows,bi)
        a,l,r=pass_with_prefix(net,tok,idx,show,ops,left,right,mode)
        need=(ops>=0)&(ops<4)
        op_ok=(ops==a)
        left_ok=left.gather(-1,l[...,None]).squeeze(-1)
        right_ok=right.gather(-1,r[...,None]).squeeze(-1)
        # Commutes only for addition and multiplication. Both exact-label
        # accuracy and semantic orientation-invariant accuracy are kept.
        flipped=(left.gather(-1,r[...,None]).squeeze(-1)&right.gather(-1,l[...,None]).squeeze(-1))
        comm=(ops==0)|(ops==2)
        strict=op_ok&left_ok&right_ok
        equivalent=op_ok&((left_ok&right_ok)|(comm&flipped))
        full=torch.where(need,strict,op_ok|(ops==-100)).all(-1)
        eqfull=torch.where(need,equivalent,op_ok|(ops==-100)).all(-1)
        totals.update(tasks=len(bi),actions=int(need.sum()),strict_moves=int((strict&need).sum()),
                      semantic_moves=int((equivalent&need).sum()),right_op=int((op_ok&need).sum()),
                      operands=int((need&left_ok&right_ok).sum()),
                      stopped_right=int((op_ok&(ops==4)).sum()),strict_full=int(full.sum()),
                      semantic_full=int(eqfull.sum()),first_strict=int(strict[:,0].sum()))
        for j in range(ops.shape[1]):
            t=by_position.setdefault(j+1,Counter())
            t.update(n=int(need[:,j].sum()),right=int((strict[:,j]&need[:,j]).sum()))
    return dict(total=totals,by_position=by_position)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("original",type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    begin=time.process_time()
    vocab,b,groups=split(a.data)
    with np.load(a.original,allow_pickle=False) as w:
        assert w["vocab"].tolist()==vocab
        f=Planner(len(vocab))
        f.load_state_dict({k:torch.from_numpy(w[k].copy()) for k in w.files if k!="vocab"})
    f.eval()
    modes={tag:measure(f,b["structural_holdout"],tag)
           for tag in ("free","all","positions","operation")}
    # Match the published historical batch construction before interpreting ablations.
    assert modes["free"]["total"]["strict_moves"]==140 and modes["free"]["total"]["strict_full"]==1
    padding_check=measure(f,b["structural_holdout"],"free",chunk=32)
    print(json.dumps(dict(groups=groups,padding_check=padding_check,source_weights=hashlib.sha256(a.original.read_bytes()).hexdigest(),
                          modes=modes,cpu_seconds=time.process_time()-begin),indent=2))
