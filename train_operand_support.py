"""Matched warm training of explicit quantity relevance on official checked traces."""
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
from learned_operation_triplets import OperationTriplets, triplet_loss
from train_constant_planner import batch,prepare


def support_loss(logits,visible,left,right):
    """Ignore pointers ambiguous solely because equal values occur repeatedly."""
    m=visible.shape[1]
    any_gold=(left[:,:,:m]|right[:,:,:m]).any(1)
    unique_left=left[:,:,:m]&(left.sum(2,keepdim=True)==1)
    unique_right=right[:,:,:m]&(right.sum(2,keepdim=True)==1)
    positive=(unique_left|unique_right).any(1)
    keep=visible&(positive|~any_gold)
    loss=F.binary_cross_entropy_with_logits(logits,positive.to(logits.dtype),reduction="none")
    return (loss*keep).sum()/keep.sum().clamp_min(1)


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    base,v,cfg=load_checkpoint(a.base)
    if cfg["triplets"]!="reconciled" or cfg.get("triplet_width",96)!=96 or cfg["seed"]!=a.seed:
        raise ValueError("support study requires same-seed published reconciled96")
    vocab,constants,data=prepare(a.data)
    if v!=vocab or cfg["constants"]!=[str(x) for x in constants]:
        raise ValueError("different training pipeline")
    net=OperationTriplets(len(v),True,True,support=a.route)
    check=net.load_state_dict(base.state_dict(),strict=False)
    expected={k for k in net.state_dict() if k.startswith("support_")}
    if set(check.missing_keys)!=expected or check.unexpected_keys:
        raise ValueError("unexpected base layout")
    opt=torch.optim.AdamW(net.parameters(),lr=.0004)
    source_sha=sha256(a.base.read_bytes()).hexdigest()
    contract={**cfg,"support_route":a.route,"support_seed":a.seed,"support_lr":.0004,
              "support_weight":.35,"support_base_sha256":source_sha}
    a.out.mkdir(parents=True,exist_ok=True)
    checkpoint=a.out/"resume.pt"
    start=0
    history=[]
    if a.resume:
        obj=torch.load(checkpoint,weights_only=True,map_location="cpu")
        if obj["contract"]!=contract or not 0<obj["step"]<=a.steps:
            raise ValueError("wrong continuation")
        start=obj["step"];history=obj["history"]
        net.load_state_dict(obj["model"])
        opt.load_state_dict(obj["optimizer"])
    elif checkpoint.exists():
        raise FileExistsError(checkpoint)
    rows=data["enhanced"]["train"]
    t,c=time.perf_counter(),time.process_time()
    for j in range(start+1,a.steps+1):
        r=np.random.default_rng(np.random.SeedSequence([66209,a.seed,j]))
        tok,p,m,o,l,q=batch(rows,r.integers(0,len(rows),cfg["batch"]))
        op,_,_,cube,vis=net(tok,p,m,o.shape[1],with_cube=True,with_support=True)
        plan=triplet_loss(op,cube,o,l,q)
        auxiliary=support_loss(vis,m,l,q)
        loss=plan+.35*auxiliary
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if j%100==0 or j==a.steps:
            log=dict(step=j,plan=float(plan.detach()),aux=float(auxiliary.detach()),
                     gain=float(net.support_gain.tanh().clamp_min(0).detach()))
            history.append(log)
            save(checkpoint,dict(model=net.state_dict(),optimizer=opt.state_dict(),step=j,
                                 history=history,contract=contract))
            print(json.dumps(log),flush=True)
    wall,cpu=time.perf_counter()-t,time.process_time()-c
    w=a.out/"weights.npz"
    np.savez_compressed(w,metadata=np.asarray(json.dumps(contract,sort_keys=True)),vocab=np.asarray(v),
                        **{k:x.detach().numpy() for k,x in net.state_dict().items()})
    out=dict(config=contract,steps=a.steps,start=start,wall=wall,cpu=cpu,history=history,
             peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,
             weights_sha256=sha256(w.read_bytes()).hexdigest(),parameters=sum(p.numel() for p in net.parameters()))
    (a.out/"result.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--route",choices=("detached","linked"),required=True)
    p.add_argument("--steps",type=int,default=450)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=1200 or not 1<=a.threads<=4:
        p.error("local experiment budget")
    run(a)
