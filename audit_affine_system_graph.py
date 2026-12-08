"""Offline reference for paired two-variable affine input graph certificates."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import numpy as np
import torch

from affine_system_graph import system_graph
from audit_adaptive_rational_input import fits,load_stack
from audit_learned_rational_input import hash_doc
from portable_optimizer import public_model
from train_affine_tree_gate import as_values,expected_op
from train_discrete_linear_system import make,source,normalized,SystemGates
from train_discrete_gcd import decode
from train_signed_register_route import bits

X,Y="x","y"
W=16


def terms(a,b,c):
    return (X,Y,a,b,c),((2,0,2),(2,1,3),(0,5,6),(0,7,4))


def panel():
    q=make();select={"general":24,"rank_one":16,"contradiction":16,"zero_matrix":12,"width_bound":8,"crafted":8}
    out=[];r=Random(1461057136)
    for name,v in q:
        if not select[name]:continue
        select[name]-=1;g=[]
        for a,b,c in (v[:3],v[3:]):
            x,y,z=[F(r.randint(-3,3),r.choice((1,2,3))) for _ in range(3)]
            g.append((terms(a+x,b+y,z),terms(x,y,z+c)))
        out.append((name,tuple(g)))
    bad=(
        ((X,Y),((2,0,1),(1,2,2))),
        ((X,Y),((3,0,1),)),
        ((X,Y,F(0)),((3,0,2),)),
        ((X,Y,F(32768),F(4)),((2,0,2),(2,4,3),(1,5,5))),
        ((X,Y),((0,0,3),)),
        ((X,Y),((1,0,0),(2,2,1),(3,1,3))),
    )
    for i in range(12):
        good=terms(F(1),F(-1),F(i+1))
        u=[(good,good),(good,good)]
        z=list(u[i%2]);z[i//2%2]=bad[i%6];u[i%2]=tuple(z)
        out.append(("refused_graph",tuple(u)))
    return out


def enc(g):
    leaves,nodes=g
    tag=[];s=[];n=[];d=[]
    for q in leaves:
        v={X:1,Y:2}.get(q,0);tag.append(v)
        x=F(0) if v else q
        s.append(x<0);n.append(bits(abs(x.numerator),W));d.append(bits(x.denominator,W))
    return *(np.asarray(x,dtype=np.uint8) for x in (tag,s,n,d)),nodes


def independent(g):
    leaves,nodes=g;q=lambda u:F(u)
    v=[];trace=[]
    for z in leaves:
        v.append((q(1),q(0),q(0)) if z==X else (q(0),q(1),q(0)) if z==Y else (q(0),q(0),z))
    for i,(op,l,r) in enumerate(nodes):
        if not(0<=op<4 and 0<=l<len(v) and 0<=r<len(v)):
            return "invalid_node",i,trace,None
        a,b=v[l],v[r];la=bool(a[0] or a[1]);lb=bool(b[0] or b[1]);c=b[2]
        k=expected_op(op,la,lb,bool(c))
        if k in (5,6,7):return {5:"nonlinear_product",6:"variable_divisor",7:"zero_divisor"}[k],i,trace,None
        if op in (0,1):f=tuple(x+y if op==0 else x-y for x,y in zip(a,b))
        elif op==2:f=tuple(b[2]*x for x in a) if la else tuple(a[2]*y for y in b)
        else:f=tuple(x/c for x in a)
        if any(not fits(n,W) for n in f):return "overflow",i,trace,None
        trace.append((k,f));v.append(f)
    return "ok",None,trace,v[-1]


def truth(eq):
    graphs=[];coef=[];rows=[]
    for i,row in enumerate(eq):
        vals=[]
        for j,g in enumerate(row):
            status,why,t,v=independent(g);graphs.append((status,why,t,v))
            if status!="ok":return (i,("left","right")[j]),status,graphs,rows,None
            vals.append(v)
        a,b=vals;d=(a[0]-b[0],a[1]-b[1],b[2]-a[2]);coef.extend(d)
        rows.append(tuple((j,x) for j,x in enumerate(d) if fits(x,W)))
        if any(not fits(x,W) for x in d):return (i,"residual"),"overflow",graphs,rows,None
    out=source(coef)
    return "system",out[1],graphs,rows,out


def real(z):
    gs=[(q["status"],q["node"],[(a,as_values(v)) for a,v in q["trace"]],as_values(q["result"])) for q in z["graphs"]]
    rr=[]
    for r in z["rows"]:
        v=[]
        for _,i,s,n,d in r:
            a,b=decode(n[None])[0],decode(d[None])[0]
            v.append((i,F(-a if s else a,b)))
        rr.append(tuple(v))
    return z["stage"],z["status"],gs,rr,normalized(z["system"]) if z["system"] is not None else None


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seal",action="store_true")
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--threads",type=int,default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--out",type=Path);a=p.parse_args()
    rows=panel();keys=[truth(r) for _,r in rows]
    h=dict(n=len(rows),inputs=hash_doc(rows),references=hash_doc(keys))
    if a.seal:print(json.dumps(h,indent=2))
    else:
        if a.seed is None or a.out is None:p.error("--seed and --out required")
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);t=perf_counter();c=process_time()
        mm=SystemGates().eval();mm.load_state_dict(public_model(a.stack/f"neural-discrete-system-v1-{a.seed}-step420.npz")[0])
        _,backend,ar,gate,*_=load_stack(a.stack,a.seed);sc,pv=mm.compiled()
        groups={};errors=[]
        for i,((g,r),k) in enumerate(zip(rows,keys)):
            z=real(system_graph(tuple(tuple(enc(x) for x in row) for row in r),backend,ar,gate,sc,pv))
            v=groups.setdefault(g,[0,0]);v[0]+=int(z==k);v[1]+=1
            if z!=k:errors.append([i,z[:2],k[:2]])
        y=dict(seal=h,seed=a.seed,groups=groups,errors=errors,wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)
        a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(y,indent=2)+"\n");tmp.replace(a.out)
        print(json.dumps(y))
