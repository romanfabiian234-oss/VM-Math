"""Matched positive-integer value prediction on verified used intermediate registers."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from audit_latent_value_targets import used_register_values
from learned_arithmetic_chain import save
from learned_gsm_baseline import read
from learned_latent_register_values import regression
from learned_operation_triplets import OperationTriplets,triplet_loss
from learned_quantity_supervision import prefix_mask
from train_constant_planner import batch,prepare

AUX=.20


def targets(gsm,rows,ids,const):
    q=read(gsm,"train")
    labels=[];stable=[]
    for i,(p,item) in enumerate(zip(ids,rows,strict=True)):
        current=used_register_values(q[p],item,const)
        if current:
            stable.append((p,current))
        labels.extend((i,j,u,v,k-1) for j,u,v,k,_ in current)
    seal=sha256(json.dumps(stable,separators=(",",":")).encode()).hexdigest()
    return labels,seal,len(stable)


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    boot=perf_counter()
    old,vo,c=load_checkpoint(a.base)
    if c.get("triplets")!="reconciled" or any(c.get(k) for k in ("proof_schedule","paired_replay","step_reading","typed_quantity_supervision",
        "authentic_rationale_observer","latent_value_observer","support_route","operand_kind")):
        raise ValueError("expected canonical original warm model")
    v,co,p,i=prepare(a.gsm,include_source_ids=True)
    if v!=vo:
        raise ValueError("checkpoint input layout changed")
    seed=c["seed"]
    torch.manual_seed(seed)
    cases=p["enhanced"]["train"]
    labels,seal,distinct=targets(a.gsm,cases,i["enhanced"]["train"],co)
    gate=json.loads(a.gate.read_text())
    if not gate["gate"] or gate["source_sha256"]!=sha256((a.gsm/"train.jsonl").read_bytes()).hexdigest() or (
        gate["target_sha256"]!=seal or gate["targets"]!=len(labels) or gate["candidate_sources"]!=distinct):
        raise ValueError("training targets differ from audited train-only scope")
    model=OperationTriplets(len(v),True,True,value_head=True)
    miss,extra=model.load_state_dict(old.state_dict(),strict=False)
    if set(miss)!={"value_head.value.weight","value_head.value.bias"} or extra:
        raise ValueError("planner weights cannot be loaded unchanged")
    opt=torch.optim.AdamW(model.parameters(),lr=.00035)
    main=[p for n,p in model.named_parameters() if not n.startswith("value_head.")]
    c=dict(c,latent_value_observer=a.arm,target_sha256=seal,position_count=len(labels),candidate_sources=distinct,
           initial_sha256=sha256(a.base.read_bytes()).hexdigest(),value_weight=AUX,
           register_classes=["units digit","tens digit","decimal length minus one"],train_steps=a.steps)
    a.out.mkdir(parents=True,exist_ok=True)
    resume=a.out/"resume.pt"
    counts=Counter()
    if a.resume:
        b=torch.load(resume,weights_only=True,map_location="cpu")
        if b["contract"]!=c or not 0<b["step"]<=a.steps:
            raise ValueError("wrong resume input")
        model.load_state_dict(b["model"]);opt.load_state_dict(b["optimizer"])
        first=b["step"];history=b["history"];counts.update(history[-1]["totals"])
    else:
        if resume.exists():
            raise FileExistsError(resume)
        first=0;history=[]
    t0,t1=perf_counter(),process_time()
    model.train()
    for j in range(first+1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([905023,seed,j]))
        standard=rng.integers(0,len(cases),24)
        chosen=[labels[k] for k in rng.integers(0,len(labels),8)]
        indexes=np.concatenate((standard,[t[0] for t in chosen]))
        x,p,visible,o,l,r=batch(cases,indexes)
        out=model(x,p,visible,o.shape[1],with_cube=True,with_unit_states=True)
        mask=prefix_mask(out[:3],o,l,r)
        slots=(torch.arange(24,32),torch.tensor([z[1] for z in chosen]))
        y=torch.tensor([z[2:] for z in chosen])
        cost,n=regression(model.value_head,out[-1][1],slots,mask,y,linked=a.arm=="linked")
        ordinary=triplet_loss(out[0],out[3],o,l,r)
        total=ordinary if cost is None else ordinary+AUX*cost
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(main,1.)
        torch.nn.utils.clip_grad_norm_(model.value_head.parameters(),1.)
        opt.step()
        counts.update(candidate_positions=8,used_positions=n)
        if j%100==0 or j==a.steps:
            z=dict(step=j,plan_loss=float(ordinary.detach()),value_loss=float(cost.detach()) if cost is not None else None,totals=dict(counts))
            history.append(z)
            save(resume,dict(step=j,contract=c,history=history,model=model.state_dict(),optimizer=opt.state_dict()))
            print(json.dumps(z),flush=True)
    result=dict(config=c,steps=a.steps,starting_step=first,history=history,counts=dict(counts),
                wall_seconds=perf_counter()-t0,cpu_seconds=process_time()-t1,including_setup_seconds=perf_counter()-boot,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(c,sort_keys=True)),vocab=np.asarray(v),
                            **{k:x.detach().numpy() for k,x in model.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    result["weights_sha256"]=sha256(w.read_bytes()).hexdigest()
    tmp=a.out/"result.tmp";tmp.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    tmp.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","base","gate","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",choices=("detached","linked"),required=True)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--steps",type=int,default=600)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=900:
        p.error("pilot duration exceeds budget")
    print(json.dumps(run(a),sort_keys=True,indent=2))
