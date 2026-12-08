"""Warm original VM-Math with a controlled fraction of semantic paired data."""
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
from learned_operation_triplets import OperationTriplets,triplet_loss
from paired_gradient import set_domain_gradients
from paired_pointer_corpus import load
from train_constant_planner import batch,prepare
from train_paired_context import extended_vocab

DOMAIN_GRADIENT_MODES = ("fixed-grad", "capped-grad")


def sample(ordinary,pairs,size,seed,j,mode):
    r=np.random.default_rng(np.random.SeedSequence([69737,seed,j]))
    ids=r.integers(0,ordinary,size)
    choice=r.integers(0,pairs,size//8)
    if mode=="ordinary":
        return ids, np.empty(0,dtype=np.int64)
    return ids[:size-size//4],np.stack((2*choice,2*choice+1),axis=-1).flatten()


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    base,old,cfg=load_checkpoint(a.base)
    torch.manual_seed(cfg["seed"])
    official,constants,panel=prepare(a.gsm)
    if official!=old or cfg.get("triplets")!="reconciled" or cfg.get("support_route") or cfg.get("operand_kind"):
        raise ValueError("expected original reconciled width96")
    data=a.data/"train.jsonl"
    vocab=extended_vocab(old,data)
    custom=[x[0] for x in load(a.data,vocab,constants,"train")]
    ordinary=panel["enhanced"]["train"]
    reading=getattr(a,"step_reading",None)
    net=OperationTriplets(len(vocab),True,True,step_reading=reading)
    dest=net.state_dict()
    src=base.state_dict()
    extra={"step_query.weight","step_key.weight","step_value.weight","step_read_gain"} if reading else set()
    if set(dest)-set(src)!=extra or set(src)-set(dest):
        raise ValueError("incompatible warm state")
    with torch.no_grad():
        for k,t in src.items():
            if k=="emb.weight":
                dest[k][:len(old)].copy_(t)
            else:
                if t.shape!=dest[k].shape:
                    raise ValueError(f"unsupported changed tensor {k}")
                dest[k].copy_(t)
    net.load_state_dict(dest)
    opt=torch.optim.AdamW(net.parameters(),lr=.00035)
    c=dict(cfg,paired_replay=a.mode,paired_source_sha256=sha256(data.read_bytes()).hexdigest(),
           paired_initial_sha256=sha256(a.base.read_bytes()).hexdigest(),paired_lr=.00035,
           vocabulary_size=len(vocab),paired_fraction=.25 if a.mode=="replay" else 0.)
    split_grad=a.mode in DOMAIN_GRADIENT_MODES
    if split_grad:
        c.update(paired_fraction=.25, domain_loss_weights=[.75,.25],
                 gradient_norm_ratio_cap=1. if a.mode=="capped-grad" else None,
                 global_gradient_clip=1., normalization="domain_mean_then_weighted")
    if reading:
        if a.mode!="fixed-grad":
            raise ValueError("the step-reader experiment uses fixed-grad only")
        c.update(step_reading=reading,read_parameters=sum(dest[k].numel() for k in extra))
    a.out.mkdir(parents=True,exist_ok=True)
    ck=a.out/"resume.pt"
    history=[]
    first=0
    if a.resume:
        state=torch.load(ck,weights_only=True,map_location="cpu")
        if state["contract"]!=c or not 0<state["step"]<=a.steps:
            raise ValueError("invalid replay continuation")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history=state["history"];first=state["step"]
    elif ck.exists():
        raise FileExistsError(ck)
    net.train()
    named=list(net.named_parameters())
    t,cs=perf_counter(),process_time()
    for j in range(first+1,a.steps+1):
        common,rare=sample(len(ordinary),len(custom)//2,cfg["batch"],cfg["seed"],j,a.mode)
        rows=[ordinary[i] for i in common]+[custom[i] for i in rare]
        def loss_for(examples):
            x,p,m,o,l,r=batch(examples,np.arange(len(examples)))
            op,_,_,cube=net(x,p,m,o.shape[1],with_cube=True)
            return triplet_loss(op,cube,o,l,r)
        opt.zero_grad(set_to_none=True)
        milestone=j%100==0 or j==a.steps
        domain_info={}
        if split_grad:
            n=len(common)
            real_loss,syn_loss=loss_for(rows[:n]),loss_for(rows[n:])
            scale,alignment=set_domain_gradients(
                named,real_loss,syn_loss,capped=a.mode=="capped-grad",
                by_group=milestone or j%10==0)
            loss=.75*real_loss.detach()+.25*syn_loss.detach()
            if milestone or j%10==0:
                domain_info=dict(real_loss=float(real_loss.detach()),synthetic_loss=float(syn_loss.detach()),
                                 synthetic_scale=scale,alignment=alignment)
        else:
            loss=loss_for(rows)
            loss.backward()
        unclipped=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if domain_info or milestone:
            z=dict(step=j,loss=float(loss.detach()))
            if domain_info:
                z.update(domain_info,mixed_norm_before_clip=float(unclipped))
            history.append(z)
        if milestone:
            save(ck,dict(step=j,contract=c,history=history,model=net.state_dict(),optimizer=opt.state_dict()))
            print(json.dumps(z),flush=True)
    wall,cpu=perf_counter()-t,process_time()-cs
    w=a.out/"weights.npz"
    temp=a.out/"weights.tmp"
    with temp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(c,sort_keys=True)),vocab=np.asarray(vocab),
                            **{k:v.detach().numpy() for k,v in net.state_dict().items()})
    temp.replace(w)
    out=dict(config=c,steps=a.steps,starting_step=first,history=history,wall_seconds=wall,cpu_seconds=cpu,
             peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
             weights_sha256=sha256(w.read_bytes()).hexdigest())
    (a.out/"result.tmp").write_text(json.dumps(out,indent=2)+"\n")
    (a.out/"result.tmp").replace(a.out/"result.json")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","base","data","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--mode",choices=("ordinary","replay",*DOMAIN_GRADIENT_MODES),required=True)
    p.add_argument("--steps",type=int,default=850)
    p.add_argument("--step-reading",choices=("static","dynamic"))
    p.add_argument("--threads",type=int,choices=(1,2,3),default=2)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 100<=a.steps<=1500:
        p.error("pilot limit")
    print(json.dumps(run(a),indent=2))
