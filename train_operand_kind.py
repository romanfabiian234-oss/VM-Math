"""Matched per-step operand-kind supervision, with or without neural routing."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch
from torch.nn import functional as F

from audit_constant_planner_external import load_checkpoint
from learned_arithmetic_chain import save
from learned_operation_triplets import OperationTriplets,triplet_loss
from learned_trace_planner import MENTIONS
from train_constant_planner import CORE,batch,prepare


def kind_loss(z,op,left,right):
    observed=(op>=0)&(op<4)
    if not bool(observed.any()):
        return z.sum()*0.
    truth=op[observed]
    selected=z[observed][torch.arange(len(truth)),truth]
    def membership(y):
        y=y[observed]
        return torch.stack(tuple(t.any(-1) for t in (
                            y[:,:MENTIONS],y[:,MENTIONS:CORE],y[:,CORE:])),1)
    mask=(membership(left)[:,:,None]&membership(right)[:,None,:]).flatten(1)
    return (selected.logsumexp(-1)-selected.masked_fill(~mask,-1e8).logsumexp(-1)).mean()


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    base,v,cfg=load_checkpoint(a.base)
    words,constants,d=prepare(a.data)
    if cfg["triplets"]!="reconciled" or cfg["seed"]!=a.seed or v!=words or cfg["constants"]!=[str(x) for x in constants]:
        raise ValueError("wrong source")
    net=OperationTriplets(len(v),True,True,kind_mode=a.route)
    report=net.load_state_dict(base.state_dict(),strict=False)
    if set(report.missing_keys)!={"kind_head.weight","kind_head.bias"} or report.unexpected_keys:
        raise ValueError("wrong warm state")
    opt=torch.optim.AdamW(net.parameters(),lr=.00035)
    cfg=dict(cfg,operand_kind=a.route,kind_lr=.00035,
             kind_base_sha256=sha256(a.base.read_bytes()).hexdigest())
    a.out.mkdir(parents=True,exist_ok=True)
    p=a.out/"resume.pt"
    history=[]
    start=0
    if a.resume:
        x=torch.load(p,weights_only=True,map_location="cpu")
        if x["contract"]!=cfg or not 0<x["step"]<=a.steps:
            raise ValueError("wrong continuation")
        start=x["step"]; history=x["history"]
        net.load_state_dict(x["model"])
        opt.load_state_dict(x["optimizer"])
    elif p.exists():
        raise FileExistsError(p)
    train=d["enhanced"]["train"]
    begin,cs=time.perf_counter(),time.process_time()
    for j in range(start+1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([218014,a.seed,j]))
        tok,pos,vv,o,l,r=batch(train,rng.integers(0,len(train),cfg["batch"]))
        ops,_,_,cube,kinds=net(tok,pos,vv,o.shape[1],with_cube=True,with_kind=True)
        aux=kind_loss(kinds,o,l,r)
        main=triplet_loss(ops,cube,o,l,r)
        loss=main+.35*aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if j%100==0 or j==a.steps:
            log=dict(step=j,kind_loss=float(aux.detach()),plan_loss=float(main.detach()))
            history.append(log)
            save(p,dict(step=j,model=net.state_dict(),optimizer=opt.state_dict(),history=history,contract=cfg))
            print(json.dumps(log),flush=True)
    wall,cpu=time.perf_counter()-begin,time.process_time()-cs
    out=a.out/"weights.npz"
    np.savez_compressed(out,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),vocab=np.asarray(v),
                        **{k:x.detach().numpy() for k,x in net.state_dict().items()})
    return dict(config=cfg,training_rows=len(train),start=start,steps=a.steps,history=history,
                wall_seconds=wall,cpu_seconds=cpu,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                weights_sha256=sha256(out.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--route",choices=("aux","linked"),required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,choices=(1,2,3),default=2)
    p.add_argument("--steps",type=int,default=500)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 100<=a.steps<=1200:
        p.error("local pilot budget")
    print(json.dumps(run(a),indent=2))
