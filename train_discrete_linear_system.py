"""Train learned status and pivot policies for typed rational two-by-two systems."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as TF

from audit_adaptive_rational_input import fits,load_stack
from audit_learned_rational_input import hash_doc
from discrete_linear_system import LINE,NONE,PLANE,UNIQUE,jvp
from learned_arithmetic_chain import save
from train_affine_tree_gate import as_values
from train_discrete_gcd import decode
from train_signed_register_route import arrays

STEPS=420


class SystemGates(nn.Module):
    def __init__(self):
        super().__init__()
        self.status=nn.Sequential(nn.Linear(5,24),nn.GELU(),nn.Linear(24,4))
        self.pivot=nn.Sequential(nn.Linear(4,24),nn.GELU(),nn.Linear(24,5))

    @staticmethod
    def cases():
        x,d=tuple(product(range(2),repeat=5)),tuple(product(range(2),repeat=4))
        status=[UNIQUE if e else (NONE if u or v or not m and l else LINE if m else PLANE) for e,u,v,m,l in x]
        pivot=[next((i for i,v in enumerate(k) if v),4) for k in d]
        return *(torch.tensor(t,dtype=torch.float32) for t in (x,d)),*(torch.tensor(t) for t in (status,pivot))

    @torch.inference_mode()
    def compiled(self):
        x,p,_,_=self.cases()
        return tuple(v.argmax(1).numpy().astype(np.uint8).reshape(shape) for v,shape in (
            (self.status(x),(2,)*5),(self.pivot(p),(2,)*4)))


def make():
    r=Random(6433816); data=[]
    for i in range(112):
        def w():return F(r.randint(-9,9),r.randint(1,6))
        x,y,u,v,b,c=(w() for _ in range(6))
        if x*v-y*u==0:x,v,y,u=F(3),F(2),F(1),F(0)
        data.append(("general",(x,y,b,u,v,c)))
    for i in range(48):
        a=F(r.randint(-10,10),r.randint(1,7));b=F(r.randint(-10,10),r.randint(1,7));c=F(r.randint(-10,10),r.randint(1,5))
        if not (a or b):b=F(1)
        k=F(r.choice((-3,-2,0,2,3)),r.randint(1,4))
        for group,push in (("rank_one",0),("contradiction",1)):
            q=(a,b,c,a*k,b*k,c*k+push)
            data.append((group,q if i%2 else q[3:]+q[:3]))
    for i in range(12):
        data.append(("zero_matrix",(F(0),)*5+(F(i%2)*F(i-5),)))
    for i in range(12):
        z=F(r.randint(250,500))
        data.append(("width_bound",(z,z,F(1),z,z+1,F(i))))
    note=((0,1,1,0,0,0),(0,0,0,0,1,-2),(0,0,0,1,0,3),(1,1,0,1,-1,2),
          (0,3,1,2,0,1),(1,1,1,1,1,1),(1,-1,0,-2,2,1),(0,0,3,0,0,0))
    data.extend(("crafted",tuple(map(F,j))) for j in note)
    return data


def source(q,w=16,*,fused=False):
    a,b,c,d,e,f=q
    products=((a*e,b*d),(c*e,b*f),(a*f,c*d))
    trace=[];minors=[]
    xp=[]
    for j,v in enumerate(products):
        live=True
        for k,p in enumerate(v):
            if not fused and not fits(p,w):xp.append((j,k));live=False;break
            trace.append((k,j,p))
        if live:
            z=v[0]-v[1]
            if fits(z,w):minors.append(z);trace.append((2,j,z))
            else:xp.append((j,2))
    cert=tuple(sorted(trace))
    if xp:return ("minors","overflow",cert,None,None,None,min(xp))
    da,dx,dy=minors
    if da:
        answer=(dx/da,dy/da)
        fail=next((i for i,v in enumerate(answer) if not fits(v,w)),None)
        if fail is not None:return ("terminal","overflow",cert,tuple(minors),None,None,(fail,0))
        assert a*answer[0]+b*answer[1]==c and d*answer[0]+e*answer[1]==f
        return ("terminal",UNIQUE,cert,tuple(minors),None,answer,None)
    if dx or dy or not (a or b or d or e) and (c or f):
        return ("terminal",NONE,cert,tuple(minors),None,None,None)
    if not (a or b or d or e):return ("terminal",PLANE,cert,tuple(minors),None,None,None)
    coef=(a,b,d,e);j=next(i for i,p in enumerate(coef) if p)
    v=coef[j^1]/coef[j];rhs=(c if j<2 else f)/coef[j]
    # Verify the selected line on two distinct points, not only one coincidental solution.
    points=[(rhs-v*t,t) if j%2==0 else (t,rhs-v*t) for t in (0,1)]
    for x,y in points:assert a*x+b*y==c and d*x+e*y==f
    bad=next((i for i,k in enumerate((v,rhs)) if not fits(k,w)),None)
    if bad is not None:return ("terminal","overflow",cert,tuple(minors),j,None,(bad,0))
    return ("terminal",LINE,cert,tuple(minors),j,(v,rhs),None)


def normalized(z):
    def read(s,a,b):
        u,v=decode(a[None])[0],decode(b[None])[0]
        return F(-u if s else u,v)
    steps=tuple(sorted((k,j,read(s,a,b)) for k,j,s,a,b in z["trace"]))
    return (z["stage"],z["status"],steps,as_values(z["minors"]),z["pivot"],as_values(z["value"]),
            tuple(z["first_failure"]) if "first_failure" in z else None)


def bench(rows,keys,t,ar,clf,pivot):
    groups={};err=[]
    for i,((name,q),ref) in enumerate(zip(rows,keys)):
        terms=tuple((int(x<0),abs(x.numerator),x.denominator) for x in q)
        s,n,d,_=arrays(16,[(terms,())])
        z=normalized(jvp(s[0],n[0],d[0],t,ar,clf,pivot))
        k=groups.setdefault(name,dict(exact=0,n=0,checked_trace=0,expected={}))
        p=str(ref[1]);k["expected"][p]=k["expected"].get(p,0)+1
        k["n"]+=1;k["checked_trace"]+=len(ref[2]);k["exact"]+=int(z==ref)
        if z!=ref:err.append([i,z[:2],ref[:2]])
    return dict(groups=groups,failing_rows=err)


def train(a,rows,ref,h):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    m=SystemGates();o=torch.optim.AdamW(m.parameters(),lr=.016)
    x,y,c,d=m.cases()
    cfg=dict(version=1,steps=STEPS,seed=a.seed,params=sum(v.numel() for v in m.parameters()),seal=h)
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";j0=0;hist=[]
    if a.resume:
        z=torch.load(cp,weights_only=True,map_location="cpu")
        if z["contract"]!=cfg or not 0<z["step"]<=STEPS:raise ValueError("resume")
        o.load_state_dict(z["optimizer"]);m.load_state_dict(z["model"]);j0=z["step"];hist=z["history"]
    elif cp.exists():raise FileExistsError(cp)
    begin=perf_counter();c0=process_time()
    end=a.stop_step if a.stop_step else STEPS
    if not j0<end<=STEPS or end%84:
        raise ValueError("stop must advance to a durable checkpoint boundary")
    for step in range(j0+1,end+1):
        loss=TF.cross_entropy(m.status(x),c)+TF.cross_entropy(m.pivot(y),d)
        o.zero_grad(set_to_none=True);loss.backward();o.step()
        if step%84==0:
            hist.append(dict(step=step,loss=float(loss.detach())))
            save(cp,dict(step=step,model=m.state_dict(),optimizer=o.state_dict(),contract=cfg,history=hist))
    if end<STEPS:
        w=a.out/"weights.partial.npz";tmp=w.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                                **{k:v.detach().numpy() for k,v in m.state_dict().items()})
        tmp.replace(w)
        out=dict(config=cfg,step=end,state="paused_at_checkpoint",weights_sha256=sha256(w.read_bytes()).hexdigest(),
                 wall_seconds=perf_counter()-begin,cpu_seconds=process_time()-c0)
        tmp=a.out/"partial.tmp";tmp.write_text(json.dumps(out,indent=2)+"\n");tmp.replace(a.out/"partial.json")
        print(json.dumps(out))
        return
    cls,pivot=m.eval().compiled()
    with torch.inference_mode():
        alone=[torch.cat([z(v[None]).argmax(1) for v in ts]) for z,ts in ((m.status,x),(m.pivot,y))]
    _,t,ar,*_=load_stack(a.stack,a.seed)
    out=dict(config=cfg,history=hist,results=bench(rows,ref,t,ar,cls,pivot),
             batch_correct=[int((cls.ravel()==c.numpy()).sum()),int((pivot.ravel()==d.numpy()).sum())],
             singleton_correct=[int(z.eq(v).sum()) for z,v in zip(alone,(c,d))],
             wall_seconds=perf_counter()-begin,cpu_seconds=process_time()-c0)
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in m.state_dict().items()})
    tmp.replace(w);out["weights_sha256"]=sha256(w.read_bytes()).hexdigest()
    tmp=a.out/"result.tmp";tmp.write_text(json.dumps(out,indent=2)+"\n");tmp.replace(a.out/"result.json")
    print(json.dumps(out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seal",action="store_true")
    p.add_argument("--threads",type=int,default=1);p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--out",type=Path);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--resume",action="store_true");p.add_argument("--stop-step",type=int);a=p.parse_args()
    rows=make();k=[source(q) for _,q in rows];h=dict(n=len(rows),inputs=hash_doc(rows),references=hash_doc(k))
    if a.seal:print(json.dumps(h,indent=2))
    elif a.seed is None or a.out is None:p.error("--seed and --out required")
    else:train(a,rows,k,h)
