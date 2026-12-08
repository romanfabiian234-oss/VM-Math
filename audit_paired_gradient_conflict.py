"""Measure train-only task gradient alignment before changing an optimizer."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from learned_operation_triplets import triplet_loss
from paired_pointer_corpus import load
from train_constant_planner import batch,prepare


def gradient(net,rows,thetas):
    t,p,m,o,l,r=batch(rows,np.arange(len(rows)))
    op,_,_,cube=net(t,p,m,o.shape[1],with_cube=True)
    z=triplet_loss(op,cube,o,l,r)
    gg=torch.autograd.grad(z,thetas,allow_unused=True)
    return {k:g.detach() for (k,p),g in zip(net.named_parameters(),gg,strict=True) if g is not None}


def alignment(a,b,selected):
    common=[(a[k],b[k]) for k in a if k in b and selected(k)]
    dot=sum(float((x*y).sum()) for x,y in common)
    xx=sum(float(x.square().sum()) for x,y in common)
    yy=sum(float(y.square().sum()) for x,y in common)
    return dict(cos=dot/max((xx*yy)**.5,1e-12),syn_to_real=(yy/max(xx,1e-12))**.5)


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    start=perf_counter()
    net,v,cfg=load_checkpoint(a.weights)
    if cfg.get("paired_replay")!="ordinary":
        raise ValueError("expected matched ordinary warm model")
    net.train()
    _,c,d=prepare(a.gsm)
    authentic=d["enhanced"]["train"]
    pair=[item[0] for item in load(a.data,v,c,"train")]
    out={"all":[],"encoder":[],"operation_and_operands":[]}
    selector={"all":lambda k:True,"encoder":lambda k:k.startswith(("enc.","emb.")),
              "operation_and_operands":lambda k:k.startswith(("op.","left.","right.","key.","pair_link."))}
    params=list(net.parameters())
    g=np.random.default_rng(281355)
    for _ in range(24):
        orig=g.integers(0,len(authentic),24)
        idx=g.integers(0,len(pair)//2,4)
        pair_rows=[pair[2*j+i] for j in idx for i in (0,1)]
        x=gradient(net,[authentic[j] for j in orig],params)
        y=gradient(net,pair_rows,params)
        for k,f in selector.items():
            out[k].append(alignment(x,y,f))
    summary={k:dict(negative=sum(r["cos"]<0. for r in seq),cases=len(seq),
                    median_cos=median(r["cos"] for r in seq),median_synthetic_to_real_norm=median(r["syn_to_real"] for r in seq))
             for k,seq in out.items()}
    return dict(seed=cfg["seed"],batches=24,results=summary,samples=out,wall_seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("gsm",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("--threads",type=int,choices=(1,2,3),default=2)
    print(json.dumps(run(p.parse_args()),indent=2))
