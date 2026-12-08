"""Matched typed-quantity planner training with detached vs linked label gradients."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from learned_arithmetic_chain import save
from learned_gsm_baseline import tokens
from learned_operation_triplets import OperationTriplets,triplet_loss
from learned_quantity_supervision import loss,prefix_mask
from paired_gradient import set_domain_gradients
from train_constant_planner import batch,prepare
from train_paired_replay import sample
from typed_quantity_corpus import MANIFEST,as_tensors,compile_pairs,get_records

COEFF=.20


def weak_outputs(net,rows,observers=False):
    x,p,m,o,l,r=batch(rows,np.arange(len(rows)))
    pred=net(x,p,m,o.shape[1],with_cube=True,with_unit_states=observers)
    return pred,(o,l,r)


def make_contract(cfg,a,pin,vocab):
    return dict(cfg,typed_quantity_supervision=a.arm,typed_quantity_source=pin,
                typed_initial_sha256=sha256(a.base.read_bytes()).hexdigest(),
                typed_coeff=COEFF,vocabulary_size=len(vocab),typed_domain_weights=[.75,.25],
                typed_optim="fresh AdamW",typed_lr=.00035)


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    start=perf_counter()
    parent,old,cfg=load_checkpoint(a.base)
    torch.manual_seed(cfg["seed"])
    orig,_,common=prepare(a.gsm)
    if orig!=old or cfg.get("triplets")!="reconciled" or cfg.get("triplet_width",96)!=96 or (
        any(cfg.get(k) for k in ("typed_quantity_supervision","step_reading","operand_kind","support_route"))):
        raise ValueError("wrong base for matched experiment")
    records,pin=get_records(a.data,"train",getattr(a,"manifest",MANIFEST))
    seen={w for pair in records for row in pair["variants"] for w in tokens(row["text"])}
    vocab=old+sorted(seen-set(old))
    extras=compile_pairs(records,vocab)
    authentic=common["enhanced"]["train"]
    net=OperationTriplets(len(vocab),True,True,quantity_head=True)
    source=parent.state_dict(); dest=net.state_dict()
    if set(dest)-set(source)!={k for k in dest if k.startswith("unit_head.")} or set(source)-set(dest):
        raise ValueError("base state changed")
    with torch.no_grad():
        for k,t in source.items():
            if k=="emb.weight":
                dest[k][:len(old)].copy_(t)
            else:
                dest[k].copy_(t)
    net.load_state_dict(dest)
    opt=torch.optim.AdamW(net.parameters(),lr=.00035)
    contract=make_contract(cfg,a,pin,vocab)
    surface=getattr(a,"surface_arm",None)
    if surface:
        if a.arm!="detached" or a.manifest==MANIFEST:
            raise ValueError("surface experiment requires detached matching and its own manifest")
        contract["typed_surface_arm"]=surface
    elif getattr(a,"manifest",MANIFEST)!=MANIFEST:
        raise ValueError("alternate training content must declare its surface experiment")
    a.out.mkdir(parents=True,exist_ok=True)
    checkpoint=a.out/"resume.pt"
    if a.resume:
        saved=torch.load(checkpoint,weights_only=True,map_location="cpu")
        if saved["contract"]!=contract or not 0<saved["step"]<=a.steps:
            raise ValueError("wrong resume contract")
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        first=saved["step"];history=saved["history"]
    else:
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        first=0;history=[]
    named=list(net.named_parameters())
    planner=tuple(p for k,p in named if not k.startswith("unit_head."))
    observer=tuple(net.unit_head.parameters())
    train_start,cpu=perf_counter(),process_time()
    net.train()
    for j in range(first+1,a.steps+1):
        regular,typed=sample(len(authentic),len(extras)//2,32,cfg["seed"],j,"replay")
        p,g=weak_outputs(net,[authentic[k] for k in regular])
        l=triplet_loss(p[0],p[3],*g)
        cases=[extras[k] for k in typed]
        z,e=weak_outputs(net,[r for r,_ in cases],True)
        mask=prefix_mask(z[:3],*e)
        u=loss(net,z[4],mask,as_tensors([label for _,label in cases],e[0].shape[1]),
               linked=a.arm=="linked")
        special=triplet_loss(z[0],z[3],*e)
        opt.zero_grad(set_to_none=True)
        set_domain_gradients(named,l,special+COEFF*u,capped=False)
        torch.nn.utils.clip_grad_norm_(planner,1.)
        torch.nn.utils.clip_grad_norm_(observer,1.)
        opt.step()
        if j%100==0 or j==a.steps:
            v=dict(step=j,authentic_loss=float(l.detach()),typed_plan_loss=float(special.detach()),
                   unit_loss=float(u.detach()),typed_step_labels=int(mask.sum()))
            history.append(v)
            save(checkpoint,dict(step=j,model=net.state_dict(),optimizer=opt.state_dict(),contract=contract,history=history))
            print(json.dumps(v),flush=True)
    wall,spent=perf_counter()-train_start,process_time()-cpu
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,vocab=np.asarray(vocab),metadata=np.asarray(json.dumps(contract,sort_keys=True)),
                            **{k:x.detach().numpy() for k,x in net.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    out=dict(config=contract,starting_step=first,steps=a.steps,history=history,
             wall_seconds=wall,cpu_seconds=spent,total_seconds=perf_counter()-start,
             peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
             weights_sha256=sha256(w.read_bytes()).hexdigest())
    tmp=a.out/"result.tmp"
    tmp.write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
    tmp.replace(a.out/"result.json")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("base","gsm","data","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--arm",choices=("detached","linked"),required=True)
    p.add_argument("--manifest",type=Path,default=MANIFEST)
    p.add_argument("--surface-arm",choices=("surface-v1",))
    p.add_argument("--steps",type=int,default=850)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=1200:
        p.error("out of experiment budget")
    print(json.dumps(run(a),sort_keys=True,indent=2))
