"""Train a notation-only adjacency head and audit fresh implicit affine equations."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit_adaptive_rational_input import actual,load_stack
from audit_learned_rational_input import hash_doc
from audit_wallace_affine import input_pair
from learned_arithmetic_chain import save
from learned_math_adjacency import NUM,VAR,OPEN,CLOSE,SLASH,KEEP,MULTIPLY,REFUSE,solve_notation
from portable_optimizer import public_model
from train_unary_rational import SignRole,oracle

STEPS=440


def label(h,a,b):
    if (a==NUM and b==NUM) or (a==VAR and b in (NUM,VAR)):
        return REFUSE
    if h==SLASH and a==NUM and b in (VAR,OPEN):
        return REFUSE
    if (a==NUM and b in (VAR,OPEN)) or (a==VAR and b==OPEN) or (a==CLOSE and b in (NUM,VAR,OPEN)):
        return MULTIPLY
    return KEEP


class Adjacency(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(21,48),nn.GELU(),nn.Linear(48,3))

    @staticmethod
    def cases():
        x=tuple(product(range(7),repeat=3))
        return torch.tensor([[int(t==k) for t in p for k in range(7)] for p in x],dtype=torch.float32),torch.tensor([label(*p) for p in x])

    @torch.inference_mode()
    def compiled(self):
        return self.net(self.cases()[0]).argmax(1).numpy().astype(np.uint8).reshape((7,)*3)


def cases():
    r=Random(188377729);z=[]
    for i in range(90):
        a,b,c,d=(r.randint(2,10) for _ in range(4))
        v=r.choice("xmpzn")
        raw=(
            f"{a}{v}+{b}={c}({v}-{d})",
            f"({a}/{b}){v}+{c}={d}",
            f"({a}+{b})({v}-{c})=({d}-{a}){v}",
            f"{v}({a}+{b})=-({c})({v}+{d})",
            f"(-{v}+{a}){b}={c}-(+{d}){v}",
            f"(-{a})({v}+{b})={c}(-{v}+{d})",
            f"{a}(({v}+{b}){c})-({d}){v}=5",
            f"{a}{v}={c}*{v}+( {b}-{d})",
            f"(-1)({a}{v}-{b})=-({a}*{v}-{b})",
            f"{a}({v}+{b})={a}{v}+{a*b+1}",
        )[i%10]
        z.append(("affine",raw,None))
    z.extend(("guard",q,("notation",c)) for q,c in (
        ("2/3x=5","ambiguous_adjacency"),("x/2(3)=4","ambiguous_adjacency"),("1=5/3 (x+1)","ambiguous_adjacency"),
        ("x2=3","ambiguous_adjacency"),("xx=4","ambiguous_adjacency"),("x x=4","ambiguous_adjacency"),
        ("2 3x=4","ambiguous_adjacency"),("1+8 9x=3","ambiguous_adjacency"),
        ("2x+3y=4","multiple_variables"),("m+2r=3","multiple_variables"),
        ("5=5","variable_missing"),("x=2=3","equation_bound"),("x^3=7","token"),
        ("x/3z=2","multiple_variables"),("x/1 0=3","ambiguous_adjacency"),
        ("x=π","token"),("x=2\n","token"),("","equation_bound")
    ))
    z.extend(("mathematical_refusal",q,None) for q in (
        ("x(x-3)=0"),("(x+2)x=3"),("x/((x-2)+3)=9"),("x/(4-4)=5"),("x(x-3)-x(x-3)=0"),
        ("3x/((4-4))=2"),("(x)(x)=0"),("2(x+4)=x/(x+1)"),("(x)(x-1)=0"),
        ("(34500x)4=-1"),("x*(x-4)=0"),("(x-4)x=0"),
    ))
    return z


def seal(data):
    refs=[]
    for _,z,b in data:
        if b is None:
            _,explicit=input_pair(z);f,p=oracle(explicit,None);refs.append((f,p,explicit))
        else:refs.append(((*b,[],None,None),(),""))
    return dict(n=len(data),inputs=hash_doc(data),references=hash_doc(refs)),refs


def bench(data,refs,st,role,p,*,legacy_reason=False):
    s,*z=st;tot={};fail=[]
    for i,((which,e,guard),(expect,ps,ex)) in enumerate(zip(data,refs)):
        t=solve_notation(e,p,s,role,*z,legacy_reason=legacy_reason)
        correct=actual(t)==expect and (t["programs"]==ps and t["explicit"]==ex if guard is None else t["result"] is None)
        b=tot.setdefault(which,[0,0]);b[0]+=int(correct);b[1]+=1
        if not correct:fail.append([i,t["stage"],t["status"],expect[0],expect[1]])
    return dict(groups=tot,fail=fail)


def train(a,rows,keys,h):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    m=Adjacency();o=torch.optim.AdamW(m.parameters(),lr=.013)
    x,y=m.cases()
    wp=a.stack/f"neural-unary-rational-v1-{a.seed}-step400.npz"
    u=SignRole().eval();u.load_state_dict(public_model(wp)[0])
    cfg=dict(version=1,seed=a.seed,steps=STEPS,params=sum(q.numel() for q in m.parameters()),seal=h,
             input_unary_sha256=sha256(wp.read_bytes()).hexdigest())
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";hist=[];old=0
    if a.resume:
        b=torch.load(cp,weights_only=True,map_location="cpu")
        if b["contract"]!=cfg or not 0<b["step"]<=STEPS:raise ValueError("checkpoint")
        m.load_state_dict(b["model"]);o.load_state_dict(b["optimizer"]);old=b["step"];hist=b["history"]
    elif cp.exists():raise FileExistsError(cp)
    t=perf_counter();c=process_time()
    for j in range(old+1,STEPS+1):
        loss=F.cross_entropy(m.net(x),y)
        o.zero_grad(set_to_none=True);loss.backward();o.step()
        if j%88==0:
            hist.append(dict(step=j,loss=float(loss.detach())))
            save(cp,dict(step=j,contract=cfg,history=hist,model=m.state_dict(),optimizer=o.state_dict()))
    m.eval();p=m.compiled()
    with torch.inference_mode():ind=torch.cat([m.net(v[None]).argmax(1) for v in x])
    st=load_stack(a.stack,a.seed)
    r=dict(config=cfg,history=hist,batch_correct=int((p.ravel()==y.numpy()).sum()),singleton_correct=int(ind.eq(y).sum()),
           results=bench(rows,keys,st,u.compiled(),p,legacy_reason=True),wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:q.detach().numpy() for k,q in m.state_dict().items()})
    tmp.replace(w);r["weights_sha256"]=sha256(w.read_bytes()).hexdigest()
    tmp=a.out/"result.tmp";tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(a.out/"result.json")
    print(json.dumps(r))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seal",action="store_true")
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--threads",type=int,default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--out",type=Path)
    p.add_argument("--resume",action="store_true");a=p.parse_args();d=cases();h,k=seal(d)
    if a.seal:print(json.dumps(h,indent=2))
    elif a.seed is None or a.out is None:p.error("--seed and --out required")
    else:train(a,d,k,h)
