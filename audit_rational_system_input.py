"""Sealed independent parser/certificate audit for ASCII systems with x and y."""
import argparse
import ast
from fractions import Fraction as F
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_affine_system_graph import truth,real
from audit_learned_rational_input import hash_doc
from learned_rational_system_input import run_input
from portable_optimizer import public_model
from train_discrete_linear_system import SystemGates
from train_math_adjacency import Adjacency
from train_unary_rational import SignRole


def cases():
    r=Random(744712060)
    d=[]
    for i in range(48):
        a,b,c,z=(r.randrange(2,17) for _ in range(4))
        v,w=r.randrange(-5,6),r.randrange(-5,6)
        e,f=a*v+b*w,c*v-z*w
        if i%4==0:
            raw=(f"{a}x+{b}y={e}",f"{c}x-{z}y={f}")
            ex=(f"{a}*x+{b}*y={e}",f"{c}*x-{z}*y={f}")
        elif i%4==1:
            raw=(f"-({a}x+{b}y)={-e}",f"({c}/2)x-({z}/2)y=({f})/2")
            ex=(f"-({a}*x+{b}*y)={-e}",f"({c}/2)*x-({z}/2)*y=({f})/2")
        elif i%4==2:
            raw=(f"y({b})+x({a})={e}",f"-(y({z})-x({c}))={f}")
            ex=(f"y*({b})+x*({a})={e}",f"-(y*({z})-x*({c}))={f}")
        else:
            raw=(f"{a}(x+y)={a*(v+w)}",f"{b}(y+x)={b*(v+w)+int(i%8==7)}")
            ex=(f"{a}*(x+y)={a*(v+w)}",f"{b}*(y+x)={b*(v+w)+int(i%8==7)}")
        d.append(("systems",raw,ex,None))
    for eq,ss in (
        (("x=2","2/3y=4"),((1,"notation"),"ambiguous_adjacency")),
        (("x+z=4","y=2"),((0,"notation"),"token")),
        (("xy=3","y=2"),((0,"notation"),"ambiguous_adjacency")),
        (("x=3","y=2=1"),((1,"notation"),"equation_bound")),
        (("x=3","y=(2"),((1,"right"),"incomplete")),
        (("x=3","y=---"),((1,"right"),"incomplete")),
    ):d.append(("syntax_refusal",eq,None,ss))
    for eq,ex in (
        (("x(x-2)=1","y=2"),("x*(x-2)=1","y=2")),
        (("x=4/(y-1)","y=1"),("x=4/(y-1)","y=1")),
        (("y=3","x/(y-y)=3"),("y=3","x/(y-y)=3")),
        (("0=0","y-y=0"),("0=0","y-y=0")),
        (("x-x=1","y-y=0"),("x-x=1","y-y=0")),
        (("x=2","x=3"),("x=2","x=3")),
    ):d.append(("edge",eq,ex,None))
    return d


def independent(s):
    n=ast.parse(s,mode="eval").body
    lf=[];ins=[]
    def atom(z):
        k=len(lf);lf.append(z);return k
    def walk(q):
        if isinstance(q,ast.Name) and q.id in ("x","y"):return ("lit",atom(q.id))
        if isinstance(q,ast.Constant) and type(q.value) is int:return ("lit",atom(F(q.value)))
        if isinstance(q,ast.UnaryOp):
            i=atom(F(0));a=walk(q.operand)
            return ("op",int(isinstance(q.op,ast.USub)),("lit",i),a)
        if isinstance(q,ast.BinOp):
            op={ast.Add:0,ast.Sub:1,ast.Mult:2,ast.Div:3}[type(q.op)]
            return ("op",op,walk(q.left),walk(q.right))
        raise ValueError("not affine grammar")
    tr=walk(n)
    def post(t):
        if t[0]=="lit":return t[1]
        v,w=post(t[2]),post(t[3]);k=len(lf)+len(ins);ins.append((t[1],v,w));return k
    post(tr)
    return tuple(lf),tuple(ins)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seal",action="store_true")
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--out",type=Path);a=p.parse_args()
    rows=cases()
    answers=[truth(tuple(tuple(independent(q) for q in e.split("=")) for e in ex)) if ex else (bad[0],bad[1],None,None,None)
             for _,_,ex,bad in rows]
    h=dict(n=len(rows),inputs=hash_doc(rows),references=hash_doc(answers))
    if a.seal:print(json.dumps(h,indent=2))
    else:
        if a.out is None or a.seed is None:p.error("--seed and --out required")
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);t=perf_counter();c=process_time()
        models=(Adjacency().eval(),SignRole().eval(),SystemGates().eval())
        names=(f"neural-math-adjacency-v1-{a.seed}-step440.npz",f"neural-unary-rational-v1-{a.seed}-step400.npz",
               f"neural-discrete-system-v1-{a.seed}-step420.npz")
        for m,n in zip(models,names):m.load_state_dict(public_model(a.stack/n)[0])
        adj,u,sy=models;pa,b,ar,gate,*_=load_stack(a.stack,a.seed)
        counts={};miss=[]
        for i,((g,raw,ex,_),ref) in enumerate(zip(rows,answers)):
            z=run_input(raw,adj.compiled(),pa,u.compiled(),b,ar,gate,*sy.compiled())
            a1=real(z["cert"]) if z["cert"] is not None else (z["stage"],z["status"],None,None,None)
            ok=a1==ref and (z["explicit"]==ex if ex else z["cert"] is None)
            k=counts.setdefault(g,[0,0]);k[0]+=int(ok);k[1]+=1
            if not ok:miss.append([i,a1[:2],ref[:2]])
        r=dict(seal=h,seed=a.seed,counts=counts,failed_rows=miss,wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)
        a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(a.out)
        print(json.dumps(r))
