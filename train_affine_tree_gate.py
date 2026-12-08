"""Learn affine-tree kind selection, audit exact coefficient traces offline."""
import argparse
from fractions import Fraction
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

from affine_tree_runtime import ADD,SUB,MUL_LEFT_CONSTANT,MUL_RIGHT_CONSTANT,DIV_CONSTANT,NONLINEAR,VARIABLE_DIVISOR,ZERO_DIVISOR,run_tree
from audit_dmath_integer_router import load_backend
from learned_arithmetic_chain import save
from portable_optimizer import public_model
from train_discrete_gcd import decode
from train_four_op_register import Gate4
from train_signed_register_route import bits

STEPS=410
WIDTH=16


class AffineGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(7,24),nn.GELU(),nn.Linear(24,8))

    @staticmethod
    def inputs():
        return torch.tensor([[int(i==op) for i in range(4)]+[a,b,c] for op,a,b,c in product(range(4),range(2),range(2),range(2))],dtype=torch.float32)

    @torch.inference_mode()
    def compiled(self):
        return self.net(self.inputs()).argmax(1).numpy().astype(np.uint8).reshape(4,2,2,2)


def expected_op(op,a,b,c):
    if op==0:return ADD
    if op==1:return SUB
    if op==2:return NONLINEAR if a and b else MUL_RIGHT_CONSTANT if a else MUL_LEFT_CONSTANT
    if b:return VARIABLE_DIVISOR
    return DIV_CONSTANT if c else ZERO_DIVISOR


def data():
    root=(None,Fraction(1),Fraction(2),Fraction(3),Fraction(5),Fraction(0))
    special=[
        (root,((0,0,1),(2,6,3),(1,0,2),(3,8,4),(1,7,9))),
        (root,((2,0,0),(1,6,6))),
        (root,((1,0,0),(2,6,0),(0,7,2))),
        (root,((3,2,0),(1,6,6))),
        (root,((3,0,5),(1,6,6))),
        (root,((3,0,0),)),
        (root,((1,0,0),(3,1,6))),
        (root,((0,1,6),(1,6,6))),
        ((None,Fraction(32767),Fraction(32768)),((2,0,1),(2,3,2),(1,4,4))),
    ]
    r=Random(551200);normal=[];mixed=[]
    for i in range(64):
        x=(None,)+tuple(Fraction(r.randint(-7,8),r.randint(1,6)) for _ in range(4))
        prog=[]
        last=0
        for j in range(5+i%5):
            op=r.randrange(4)
            rhs=r.randrange(1,5)
            if op==3 and x[rhs]==0:rhs=next((t for t in range(1,5) if x[t]!=0),rhs)
            prog.append((op,last,rhs));last=5+j
        normal.append((x,tuple(prog)))
        prog=tuple((r.randrange(4),r.randrange(5+j),r.randrange(5+j)) for j in range(6))
        mixed.append((x,prog))
    return dict(crafted=special,structured_nested=normal,mixed= mixed)


def reference(item, width=WIDTH):
    init,nodes=item
    stack=[(Fraction(1),Fraction(0)) if z is None else (Fraction(0),z) for z in init]
    steps=[]
    for i,(op,l,r) in enumerate(nodes):
        if not(0<=op<4 and 0<=l<len(stack) and 0<=r<len(stack)):
            return "invalid_node",i,steps,None
        a,b=stack[l];c,d=stack[r]
        ans=expected_op(op,a!=0,c!=0,d!=0)
        if ans==NONLINEAR:return "nonlinear_product",i,steps,None
        if ans==VARIABLE_DIVISOR:return "variable_divisor",i,steps,None
        if ans==ZERO_DIVISOR:return "zero_divisor",i,steps,None
        if op==0:x,y=a+c,b+d
        elif op==1:x,y=a-c,b-d
        elif op==2:x,y=(a*d if a else b*c),b*d
        else:x,y=a/d,b/d
        if max(abs(x.numerator).bit_length(),x.denominator.bit_length(),abs(y.numerator).bit_length(),y.denominator.bit_length())>width:
            return "overflow",i,steps,None
        stack.append((x,y));steps.append((ans,(x,y)))
    return "ok",None,steps,stack[-1]


def encoding(row):
    x,nodes=row
    t=np.asarray([v is None for v in x],dtype=np.uint8);f=[Fraction(0) if v is None else v for v in x]
    s=np.asarray([v<0 for v in f],dtype=np.uint8)
    n=np.asarray([bits(abs(v.numerator),WIDTH) for v in f],dtype=np.uint8)
    d=np.asarray([bits(v.denominator,WIDTH) for v in f],dtype=np.uint8)
    return t,s,n,d,nodes


def seal(rows):
    h=lambda v:sha256(json.dumps(v,default=str,separators=(",",":")).encode()).hexdigest()
    return dict(n=len(rows),inputs=h(rows),references=h([reference(q) for q in rows]))


def as_values(v):
    if v is None:return None
    s,a,b=v
    return tuple(Fraction(-n if g else n,d) if d else None for g,n,d in zip(s,decode(a),decode(b)))


def audit(rows,backend,arith,gate):
    hits=0;steps=0;by={};wrong=0
    t=perf_counter()
    for example in rows:
        status,idx,trace,final=reference(example)
        x=run_tree(*encoding(example),backend,arith,gate)
        good=(status,idx,trace,final)==(x["status"],x["node"],[(p,as_values(v)) for p,v in x["records"]],as_values(x["value"]))
        hits+=int(good);steps+=len(trace);by[status]=by.get(status,0)+1
        wrong+=int(status!="ok" and x["status"]=="ok")
    return dict(**seal(rows),found=hits,false_accepts=wrong,expected_status=by,checked_nodes=steps,wall_seconds=perf_counter()-t)


def train(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    model=AffineGate();opt=torch.optim.AdamW(model.parameters(),lr=.018)
    f=a.stack/f"neural-four-op-register-v1-{a.seed}-step380.npz"
    state,meta=public_model(f);m=Gate4().eval();m.load_state_dict(state)
    if meta["seed"]!=a.seed or any(sha256((a.stack/k).read_bytes()).hexdigest()!=v for k,v in meta["backend_weights"].items()):
        raise ValueError("wrong stack")
    backend=load_backend(a.stack,a.seed);q=m.compiled()
    cfg=dict(version=1,seed=a.seed,steps=STEPS,params=sum(v.numel() for v in model.parameters()),arithmetic_sha256=sha256(f.read_bytes()).hexdigest())
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";old=0;history=[]
    if a.resume:
        d=torch.load(cp,weights_only=True,map_location="cpu")
        if d["contract"]!=cfg or not 1<=d["step"]<=STEPS:raise ValueError("not same route")
        model.load_state_dict(d["model"]);opt.load_state_dict(d["optimizer"]);old=d["step"];history=d["history"]
    elif cp.exists():raise FileExistsError(cp)
    x=model.inputs()
    y=torch.tensor([expected_op(op,b,c,d) for op,b,c,d in product(range(4),range(2),range(2),range(2))])
    t,c=perf_counter(),process_time()
    for i in range(old+1,STEPS+1):
        loss=F.cross_entropy(model.net(x),y)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if i%82==0:
            history.append(dict(step=i,loss=float(loss.detach())))
            save(cp,dict(step=i,model=model.state_dict(),optimizer=opt.state_dict(),contract=cfg,history=history))
    route=model.eval().compiled()
    with torch.inference_mode():one=torch.cat([model.net(p[None]).argmax(1) for p in x])
    rs={k:audit(v,backend,q,route) for k,v in data().items()}
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as fd:
        np.savez_compressed(fd,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:s.detach().numpy() for k,s in model.state_dict().items()})
    tmp.replace(w)
    out=dict(config=cfg,results=rs,history=history,weights_sha256=sha256(w.read_bytes()).hexdigest(),
        batch_correct=int((route.ravel()==y.numpy()).sum()),singleton_correct=int(one.eq(y).sum()),
        wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)
    tmp=a.out/"result.tmp";tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n");tmp.replace(a.out/"result.json")
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--out",type=Path);p.add_argument("--stack",type=Path)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--resume",action="store_true");p.add_argument("--print-seals",action="store_true")
    a=p.parse_args()
    if a.print_seals:print(json.dumps({k:seal(v) for k,v in data().items()},indent=2))
    elif None in (a.seed,a.out,a.stack):p.error("seed, out and stack required")
    else:train(a)
