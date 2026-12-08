"""Extend the typed p31 register to multiplication by zero, never division by zero."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from torch.nn import functional as F

from audit_affine_register_transfer import load
from audit_indexed_affine_register import pred
from fit_affine_readout import collect,domain,measure
from learned_arithmetic_chain import save
from train_neural_affine_register import case_body,sequence_labels


def full_domain():
    a,t=domain()
    x,o,k=a
    xx=torch.arange(31)
    a=(torch.cat((x,xx)),torch.cat((o,torch.full((31,1),2))),torch.cat((k,torch.zeros((31,1),dtype=torch.long))))
    return a,torch.cat((t,torch.zeros(31,dtype=torch.long)))


def panel(seed,n,count):
    rng=np.random.default_rng(np.random.SeedSequence([seed,n,count]))
    inputs=[];states=[]
    for i in range(count):
        x=i%31
        a=list(case_body(rng,n,31))
        # One early, one middle, one late reset. Leave a non-reset suffix.
        for where in (i%8,n//2+i%8,n-10+i%7):a[where]=(2,0)
        y,_=sequence_labels(x,a,31)
        inputs.append((x,a));states.append(y)
    u=torch.tensor([x for x,_ in inputs])
    r=torch.tensor([a for _,a in inputs])
    fingerprint=sha256(json.dumps(inputs,separators=(",",":")).encode()).hexdigest()
    return (u,r[:,:,0].contiguous(),r[:,:,1].contiguous()),torch.tensor(states),fingerprint


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    wall,cpu=perf_counter(),process_time()
    net,base=load(a.base)
    if base.get("readout_fit")!="frozen-float64-LBFGS":raise ValueError("expected certified restricted-domain head")
    x,y=full_domain()
    h,orig=collect(net,x)
    baseacc=measure(orig,y)
    actual=h.double()
    w=net.out.weight.detach().double().clone().requires_grad_(True)
    b=net.out.bias.detach().double().clone().requires_grad_(True)
    opt=torch.optim.LBFGS([w,b],lr=1.,max_iter=125,history_size=20,line_search_fn="strong_wolfe")
    cfg=dict(base,typed_multiply_by_zero=True,zero_refit_parent_sha256=sha256(a.base.read_bytes()).hexdigest(),
             zero_refit_steps=4)
    a.out.mkdir(parents=True,exist_ok=True)
    native=a.out/"resume.pt"
    if a.resume:
        check=torch.load(native,weights_only=True,map_location="cpu")
        if check["contract"]!=cfg or not 1<=check["step"]<=4:raise ValueError("wrong checkpoint")
        with torch.no_grad():
            w.copy_(check["model"]["out.weight"]);b.copy_(check["model"]["out.bias"])
        opt.load_state_dict(check["optimizer"]);start,hist=check["step"],check["history"]
    else:
        if native.exists():raise FileExistsError(native)
        start,hist=0,[]
    def fun():
        opt.zero_grad(set_to_none=True)
        val=F.cross_entropy(F.linear(actual,w,b),y)+2e-7*(w.square().mean()+b.square().mean())
        val.backward()
        return val
    for i in range(start+1,5):
        opt.step(fun)
        v=measure(F.linear(actual,w,b).detach(),y)
        hist.append(dict(block=i,correct=v["correct"],minimum_margin=v["minimum_margin"]))
        save(native,dict(step=i,contract=cfg,history=hist,model={"out.weight":w.detach(),"out.bias":b.detach()},
                         optimizer=opt.state_dict()))
    with torch.no_grad():
        net.out.weight.copy_(w);net.out.bias.copy_(b)
    h2,z=collect(net,x)
    if not torch.equal(h,h2):raise ValueError("refit changed primitive features")
    final=measure(z,y)
    paths={}
    for n,count in ((128,256),(512,128),(1024,64)):
        start,expected,dg=panel(501207,n,count)
        result=pred(net,start,"hard-indexed",128).eq(expected)
        paths[n]=dict(rows=count,full=int(result.all(1).sum()),end=int(result[:,-1].sum()),inputs_sha256=dg)
    out=a.out/"weights.npz"
    with out.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:t.detach().numpy() for k,t in net.state_dict().items()})
    out.with_suffix(".tmp").replace(out)
    return dict(seed=base["seed"],initial=baseacc,final=final,reset_paths=paths,
                old_subset_correct=int(z[:3782].argmax(-1).eq(y[:3782]).sum()),
                zero_subset_correct=int(z[3782:].argmax(-1).eq(y[3782:]).sum()),
                config=cfg,weights_sha256=sha256(out.read_bytes()).hexdigest(),
                wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--resume",action="store_true")
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
