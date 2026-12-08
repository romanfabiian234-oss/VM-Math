"""Fit the local sign-role policy and evaluate complete rational equations."""
import argparse
import ast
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

from audit_adaptive_rational_input import load_stack,actual,fits
from audit_learned_rational_input import panel,hash_doc
from expression_eval import Unsupported
from learned_arithmetic_chain import save
from learned_rational_input import solve_infix
from learned_unary_rational import (LEAF,OPEN,CLOSE,PLUS,MINUS,MUL,DIV,SKIP,ATOM_VALUE,BEGIN,END,
                                    BINARY,UNARY,solve_signed,expand)
from train_affine_tree_gate import reference

STEPS=400


def target(needs,kind):
    expect={LEAF:(ATOM_VALUE,0),OPEN:(BEGIN,1),PLUS:(UNARY,1),MINUS:(UNARY,1)}
    complete={CLOSE:(END,0),PLUS:(BINARY,1),MINUS:(BINARY,1),MUL:(BINARY,1),DIV:(BINARY,1)}
    return (expect if needs else complete).get(kind,(SKIP,needs))


class SignRole(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(9,22),nn.GELU(),nn.Linear(22,12))

    @staticmethod
    def features():
        return torch.tensor([[int(n==i) for i in range(2)]+[int(k==i) for i in range(7)]
                             for n,k in product(range(2),range(7))],dtype=torch.float32)

    @torch.inference_mode()
    def compiled(self):
        u=self.net(self.features()).argmax(1).numpy()
        return np.stack((u//2,u%2),axis=1).astype(np.uint8).reshape(2,7,2)


def rows():
    r=Random(29301305)
    out=[]
    for i in range(64):
        a,b,c=(r.randint(2,11) for t in range(3))
        signs="".join(r.choice(("+","-")) for j in range(i%5+1))
        x=[
            f"{signs}(x + {a}) = {b}",
            f"x / (-{a}) + (x + +{b}) = {c}",
            f"{a} - -({b} - (-x)) = {c}",
            f"{a} - (+x)/{b} = {c} + x",
        ][i%4]
        if i%2: left,right=x.split("=");x=f"{right} = {left}"
        out.append(("new_topology",x,None))
    out.extend(("semantic_refusal",x,None) for x in (
        "x/-(--(x-x))=1","x*x - -(x*x)=0","x = -4/(-x + +1)","x = -(1/(2-2))",
        "-65535*x*2=x","-(x*-x)=x","x=(-65535)*(-65535)","x=-(1/(-x))",
    ))
    out.extend(("invalid",e,(s,k)) for e,s,k in (
        ("x = +","right","incomplete"),("x = *2","right","role"),("x2 = 2","left","role"),
        ("x = --(2 + )","right","role"),("x = 3 -- (2","right","incomplete"),
        ("x = +2+2)","right","close"),("x = -------3","right","unary_bound"),
        ("x = -(y+2)","right","token"),("x = ++65536","right","literal_bound"),
        ("x == -2","format","equation_bound"),("(x+2)(-x)=3","left","role"),
        ("x = 1(-2)","right","role"),
    ))
    for k,(g,e,_) in enumerate(panel()):
        if g=="unary":out.append(("old_excluded",e,None))
    return out


def oracle_side(s):
    root=ast.parse(s.strip(),mode="eval").body
    leaves=[];nodes=[]
    def leaf(q):
        k=len(leaves);leaves.append(q);return (("number",str(k)),)
    def visit(z):
        if isinstance(z,ast.Name) and z.id=="x":return leaf(None)
        if isinstance(z,ast.Constant) and type(z.value) is int:return leaf(F(z.value))
        if isinstance(z,ast.UnaryOp):
            return leaf(F(0))+visit(z.operand)+(("binary",{ast.UAdd:"+",ast.USub:"-"}[type(z.op)]),)
        if isinstance(z,ast.BinOp):
            return visit(z.left)+visit(z.right)+(("binary",{ast.Add:"+",ast.Sub:"-",ast.Mult:"*",ast.Div:"/"}[type(z.op)]),)
        raise ValueError("out of audit grammar")
    c=visit(root)
    v=[]
    for k,t in c:
        if k=="number":v.append(int(t))
        else:
            r,l=v.pop(),v.pop()
            v.append(len(leaves)+len(nodes));nodes.append(("+-*/".index(t),l,r))
    return (tuple(leaves),tuple(nodes)),c


def oracle(eq,early):
    if early:return (*early,[],None,None),()
    g,codes=zip(*(oracle_side(s) for s in eq.split("=")))
    cert=[]
    for name,t in zip(("left","right"),g):
        r=reference(t);cert.append(r)
        if r[0]!="ok":return (name,r[0],cert,None,None),codes
    (a0,b0),(a1,b1)=[c[-1] for c in cert]
    a,b=a0-a1,b1-b0
    if not fits(a,16):return ("terminal",-3,cert,(None,None),None),codes
    if not fits(b,16):return ("terminal",-3,cert,(a,None),None),codes
    k=0 if a else 1 if b else 2
    if k!=0:return ("terminal",k,cert,(a,b),None),codes
    q=b/a
    return (("terminal",0,cert,(a,b),(q,)) if fits(q,16) else ("terminal",-3,cert,(a,b),None)),codes


def assess(rows,keys,stack,gate):
    p,*params=stack
    d={};failed=[];old=0;leader=0;covered=0
    # Intervene only on the expect/complete state: no changes to trained weights.
    probe=["-x","x-2","x+-3","x--3","-(-x)","+x","+(-x)","x-(-x)"]
    unchanged=0
    for x in probe:
        y=expand(x,gate)[0]
        try:z=expand(x,gate[::-1])[0]
        except Unsupported:z=None
        unchanged+=int(y==z)
    for i,((group,e,early),(ref,codes)) in enumerate(zip(rows,keys)):
        pred=solve_signed(e,p,gate,*params)
        ok=actual(pred)==ref and (pred["programs"]==codes if codes else pred["result"] is None)
        if codes:
            leader+=sum(a==b for a,b in zip(pred["programs"],codes));covered+=len(codes)
        if group in ("new_topology","old_excluded"):
            control=solve_infix(e,p,*params)
            old+=int(bool(control["programs"]) and actual(control)==ref)
        d.setdefault(group,[0,0]);d[group][0]+=int(ok);d[group][1]+=1
        if not ok:failed.append((i,pred["stage"],pred["status"],ref[0],ref[1]))
    return dict(groups=d,failed=failed,old_control_exact=old,learned_programs_exact=leader,learned_program_count=covered,
                state_flip_changed=len(probe)-unchanged)


def train(a,rows,keys,seal):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    m=SignRole();o=torch.optim.AdamW(m.parameters(),lr=.015)
    cfg=dict(version=1,seed=a.seed,steps=STEPS,params=sum(v.numel() for v in m.parameters()),seal=seal)
    x=m.features()
    y=torch.tensor([u*2+v for u,v in (target(n,k) for n,k in product(range(2),range(7)))])
    a.out.mkdir(parents=True,exist_ok=True); cp=a.out/"resume.pt";old=0;history=[]
    if a.resume:
        d=torch.load(cp,weights_only=True,map_location="cpu")
        if d["contract"]!=cfg or not 1<=d["step"]<=STEPS:raise ValueError("checkpoint contract")
        m.load_state_dict(d["model"]);o.load_state_dict(d["optimizer"]);old=d["step"];history=d["history"]
    elif cp.exists():raise FileExistsError(cp)
    t=perf_counter();c=process_time()
    for j in range(old+1,STEPS+1):
        loss=TF.cross_entropy(m.net(x),y);o.zero_grad(set_to_none=True);loss.backward();o.step()
        if j%80==0:
            history.append(dict(step=j,loss=float(loss.detach())))
            save(cp,dict(step=j,model=m.state_dict(),optimizer=o.state_dict(),contract=cfg,history=history))
    fit=perf_counter()-t
    mode=m.eval().compiled()
    with torch.inference_mode():
        single=torch.cat([m.net(v[None]).argmax(1) for v in x])
    result=assess(rows,keys,load_stack(a.stack,a.seed),mode)
    w=a.out/"weights.npz";q=w.with_suffix(".tmp")
    with q.open("wb") as fd:
        np.savez_compressed(fd,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:v.detach().numpy() for k,v in m.state_dict().items()})
    q.replace(w)
    out=dict(config=cfg,batch_correct=int(np.count_nonzero((mode[:,:,0]*2+mode[:,:,1]).ravel()==y.numpy())),
             singleton_correct=int(single.eq(y).sum()),results=result,history=history,training_seconds=fit,
             wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c,weights_sha256=sha256(w.read_bytes()).hexdigest())
    q=a.out/"result.tmp";q.write_text(json.dumps(out,indent=2)+"\n");q.replace(a.out/"result.json")
    print(json.dumps(out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--threads",type=int,default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--out",type=Path)
    p.add_argument("--seal",action="store_true");p.add_argument("--resume",action="store_true");a=p.parse_args()
    data=rows();keys=[oracle(e,ex) for _,e,ex in data]
    h=dict(n=len(data),inputs=hash_doc(data),keys=hash_doc(keys))
    if a.seal:print(json.dumps(h,indent=2))
    elif a.seed is None or a.out is None:p.error("--seed and --out required")
    else:train(a,data,keys,h)
