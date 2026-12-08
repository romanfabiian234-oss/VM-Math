"""Independent AST and register certificates for raw three-variable formulas."""
import argparse
import ast
from fractions import Fraction as F
import json
from pathlib import Path
from random import Random
import re
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import fits,load_stack
from audit_fraction_free_gauss import actual,exact_against
from audit_learned_rational_input import hash_doc
from learned_three_variable_input import equations
from portable_optimizer import public_model
from train_affine_tree_gate import as_values,expected_op
from train_discrete_gcd import decode
from train_gauss_three import GaussGates
from train_math_adjacency import Adjacency
from train_unary_rational import SignRole

TOK=re.compile(r"[0-9]+|[xyz()+*/= -]",re.ASCII)


def data():
    r=Random(3540710911);z=[]
    for i in range(54):
        a,b,c,d,e=(r.randrange(2,8) for j in range(5));x,y,z0=(r.randrange(-3,4) for j in range(3))
        f=a*(x+b)+c*y-d*z0;k=e*y-(a*z0+b);n=x+c-d*e*z0
        x1=f"{a}(x+{b})+{c}y={d}z+({f})"
        y1=f"{e}y-({a}z+{b})={k}"
        z1=f"(x+{c})/{d}-{e}z={n}/{d}"
        q=(x1,y1,z1)
        if i%3==0:q=(q[2],q[0],q[1])
        if i%4==1:
            left,right=q[0].split("=");q=(right+"="+left,)+q[1:]
        z.append(("fresh",q,None))
    for g,p in (
        ("xy=1",((0,"notation"),"ambiguous_adjacency")),
        ("x/2y=1",((0,"notation"),"ambiguous_adjacency")),
        ("x+w=1",((0,"notation"),"token")),
        ("x=1=3",((0,"notation"),"equation_bound")),
        ("x=(1",((0,"right"),"incomplete")),
        ("x=---",((0,"right"),"incomplete")),
    ):z.append(("rejected_notation",(g,"y=5","z=1"),p))
    z.extend(("edges",q,None) for q in (
        ("x+y+z=4","x+y+z=5","z=1"),
        ("x+y+z=4","2(x+y+z)=8","x+y=2"),
        ("0=0","y-y=0","z-z=0"),
        ("x(y+z)=1","y=2","z=4"),
        ("x/(2z-z)=1","y=5","z=2"),
        ("(x-x)*z=0","y/(z-z)=0","z=2"),
    ))
    return z


def reference_tokens(s):
    t=TOK.findall(s)
    if "".join(t)!=s:raise ValueError("unexpected source")
    out=[]
    for i,a in enumerate(t):
        if i:
            p=t[i-1]
            if ((p.isdigit() or p in ("x","y","z",")")) and a in ("x","y","z","(")) or (p==")" and a.isdigit()):
                out.append("*")
        out.append(a)
    return "".join(out)


def independent(term):
    tree=ast.parse(term,mode="eval").body;trace=[]
    def f(q):
        if isinstance(q,ast.Name) and q.id in ("x","y","z"):
            return tuple(F(int(q.id==w)) for w in ("x","y","z"))+(F(0),)
        if isinstance(q,ast.Constant) and type(q.value) is int:return (F(0),)*3+(F(q.value),)
        if isinstance(q,ast.UnaryOp):
            a=(F(0),)*4;b=f(q.operand)
            return op(1 if isinstance(q.op,ast.USub) else 0,a,b)
        if isinstance(q,ast.BinOp):
            o={ast.Add:0,ast.Sub:1,ast.Mult:2,ast.Div:3}[type(q.op)]
            return op(o,f(q.left),f(q.right))
        raise ValueError("unexpected AST")
    def op(i,a,b):
        k=expected_op(i,any(a[:3]),any(b[:3]),bool(b[3]))
        if k>=5:raise ValueError({5:"nonlinear_product",6:"variable_divisor",7:"zero_divisor"}[k])
        if i<2:c=tuple(x+y if i==0 else x-y for x,y in zip(a,b))
        elif i==2:c=tuple(x*b[3] for x in a) if any(a[:3]) else tuple(a[3]*y for y in b)
        else:c=tuple(x/b[3] for x in a)
        if any(not fits(x,16) for x in c):raise ValueError("overflow")
        trace.append((k,c));return c
    try:q=f(tree)
    except ValueError as e:return (str(e),len(trace),trace,None)
    return "ok",None,trace,q


def expected(rows,early):
    if early:return early[0],early[1],None,None,None,None
    explicit=[];graphs=[];row_trace=[];system=[]
    for i,row in enumerate(rows):
        b=reference_tokens(row);explicit.append(b);s=[]
        for j,w in enumerate(b.split("=")):
            k=independent(w);graphs.append(k)
            if k[0]!="ok":return ((i,"left" if j==0 else "right"),k[0],graphs,row_trace,None,explicit)
            s.append(k[-1])
        a,b=s
        col=tuple(a[j]-b[j] for j in range(3))+(b[3]-a[3],)
        row_trace.append(tuple((j,x) for j,x in enumerate(col) if fits(x,16)))
        if any(not fits(x,16) for x in col):
            return (i,"residual"),"overflow",graphs,row_trace,None,explicit
        system.append(col)
    y=exact_against(tuple(system),16,True)
    return "system",y[1][0],graphs,row_trace,y,explicit


def observed(v):
    gs=[(d["status"],d["index"],[(v,as_values(w)) for v,w in d["trace"]],as_values(d["value"])) for d in v["graph"]]
    trace=[]
    for z in v["row_trace"]:
        nums=[]
        for _,i,s,n,d in z:
            a,b=decode(n[None])[0],decode(d[None])[0];nums.append((i,F(-a if s else a,b)))
        trace.append(tuple(nums))
    return v["stage"],v["status"],gs,trace,actual(v["system"]) if v["system"] is not None else None,v["explicit"]


def load(a):
    p,b,ar,gate,*_=load_stack(a.stack,a.seed)
    z=(Adjacency().eval(),SignRole().eval(),GaussGates().eval())
    paths=(f"neural-math-adjacency-v1-{a.seed}-step440.npz",f"neural-unary-rational-v1-{a.seed}-step400.npz",
           f"neural-gauss-three-v1-unit_first-{a.seed}-step520.npz")
    for m,k in zip(z,paths):
        w,g=public_model(a.stack/k)
        if g["seed"]!=a.seed:raise ValueError("checkpoint")
        m.load_state_dict(w)
    return z[0].compiled(),p,z[1].compiled(),b,ar,gate,*z[2].compiled()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",type=Path);p.add_argument("--seal",action="store_true");a=p.parse_args()
    r=data();keys=[expected(x,g) for _,x,g in r];h=dict(n=len(r),inputs=hash_doc(r),reference=hash_doc(keys))
    if a.seal:print(json.dumps(h,indent=2))
    else:
        if a.seed is None or a.out is None:p.error("--seed and --out required")
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);t=process_time();p=load(a)
        g={};bad=[]
        for i,((k,x,early),y) in enumerate(zip(r,keys)):
            res=equations(x,*p)
            if early:z=(*observed(res)[:2],None,None,None,None)
            else:z=observed(res)
            hit=z==y
            a0=g.setdefault(k,[0,0]);a0[0]+=int(hit);a0[1]+=1
            if not hit:bad.append([i,z[:2],y[:2]])
        d=dict(seal=h,seed=a.seed,groups=g,errors=bad,cpu_seconds=process_time()-t)
        a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(d,indent=2)+"\n");tmp.replace(a.out)
        print(json.dumps(d))
