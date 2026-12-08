"""Compare independent AST trajectories and final exact states on natural formula strings."""
import argparse
import ast
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from time import process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_learned_rational_input import hash_doc
from audit_learned_scaled_gauss import compare,reference,unpack
from learned_scaled_gauss_raw import equations
from portable_optimizer import public_model
from scaled_pivot_controller import PivotModel
from train_math_adjacency import Adjacency
from train_unary_rational import SignRole
from train_value_support_verifier import atom

WORDS=re.compile(r"[0-9]+|[a-z()+*/= -]",re.ASCII)


def dataset():
    r=Random(113884311);z=[]
    for n in (4,5,6):
        names="wxyzab"[:n]
        for i in range(12):
            known=[r.randrange(-2,4) for _ in names];rows=[]
            for j,name in enumerate(names):
                c=r.randrange(2,8);v=names[(j+1)%n];w=names[(j+2)%n];h=names[(j+3)%n]
                a,b=r.randrange(1,5),r.randrange(1,5);d=r.randrange(2,6)
                f=c*(known[j]+a)+b*known[(j+1)%n]-known[(j+2)%n]-known[(j+3)%n]*d
                if (i+j)%3==0:
                    u=f"({c}({name}+{a})+{b}{v}-{w})/{d}"
                    vv=f"{h}+({f})/{d}"
                else:
                    u=f"{c}({name}+{a})+{b}{v}-{w}"
                    vv=f"{d}{h}+({f})"
                if i%3==1:u,vv=vv,u
                rows.append(u+"="+vv)
            if i%6==3:rows[-1]=rows[0]
            if i%6==4:
                le,ri=rows[0].split("=");rows[-1]=le+"=("+ri+")+1"
            r.shuffle(rows)
            z.append((f"{n}variables",names,tuple(rows),None))
    safe=("x=2","y=3","z=4")
    for e,t in (("wx=1",("ambiguous_adjacency",(0,"notation"))),("w/x=1",("variable_divisor",(0,"left"))),
        ("w(y+z)=1",("nonlinear_product",(0,"left"))),("w/(x-x)=3",("zero_divisor",(0,"left"))),
        ("w+q=2",("unknown_variable",(0,"notation"))),("w=((2",("incomplete",(0,"right"))),
        ("w=1=2",("equation_bound",(0,"notation"))),("w=0002",("literal",(0,"right")))):
        z.append(("refusals","wxyz",(e,*safe),t))
    return z


def explicit(text,names):
    part=[z for z in WORDS.findall(text) if z!=" "]
    out=[]
    for j,z in enumerate(part):
        if j:
            p=part[j-1]
            if ((p.isdigit() or p in names or p==")") and (z in names or z=="(") or
               (p==")" and z.isdigit())):out.append("*")
        out.append(z)
    return "".join(out)


def vector(term,names):
    root=ast.parse(term,mode="eval").body;steps=[]
    def decode(q):
        L=len(names);zero=(Q(0),)*(L+1)
        if isinstance(q,ast.Name) and q.id in names:return tuple(Q(n==q.id) for n in names)+(Q(0),)
        if isinstance(q,ast.Constant) and type(q.value) is int:return zero[:-1]+(Q(q.value),)
        if isinstance(q,ast.UnaryOp):
            z=decode(q.operand)
            if isinstance(q.op,ast.UAdd):return z
            if isinstance(q.op,ast.USub):
                a=tuple(-x for x in z);steps.append((1,a));return a
        if isinstance(q,ast.BinOp):
            a,b=decode(q.left),decode(q.right)
            if isinstance(q.op,ast.Add):r=tuple(x+y for x,y in zip(a,b));j=0
            elif isinstance(q.op,ast.Sub):r=tuple(x-y for x,y in zip(a,b));j=1
            elif isinstance(q.op,ast.Mult):
                if all(x==0 for x in a[:-1]):r=tuple(a[-1]*x for x in b);j=2
                elif all(x==0 for x in b[:-1]):r=tuple(x*b[-1] for x in a);j=3
                else:raise ValueError("nonlinear input")
                # both constants follow the original learned affine transition
                if not any(a[:-1]) and not any(b[:-1]):j=2
            elif isinstance(q.op,ast.Div) and not any(b[:-1]) and b[-1]:r=tuple(x/b[-1] for x in a);j=4
            else:raise ValueError("not a valid affine expression for this assessment")
            steps.append((j,r));return r
        raise ValueError("not a valid test AST")
    v=decode(root)
    return v,steps


def expected(case):
    _,names,rows,target=case
    if target is not None:return target
    ex=[explicit(r,names) for r in rows]
    phases=[];mat=[]
    for r in ex:
        (a,q),(b,p)=(vector(x,names) for x in r.split("="))
        phases.extend(((a,q),(b,p)))
        mat.append(tuple(x-y for x,y in zip(a[:-1],b[:-1]))+(b[-1]-a[-1],))
    return ex,phases,reference(mat)


def run(a,ds,ks,seal):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);tt=process_time()
    gate=PivotModel().eval();m,h=public_model(a.weights)
    if (h["mode"],h["seed"])!=("recurrent",a.seed):raise ValueError("wrong weights")
    gate.load_state_dict(m)
    adj,unary=Adjacency().eval(),SignRole().eval()
    for nn,k in ((adj,f"neural-math-adjacency-v1-{a.seed}-step440.npz"),(unary,f"neural-unary-rational-v1-{a.seed}-step400.npz")):
        q,h=public_model(a.stack/k)
        if h["seed"]!=a.seed:raise ValueError("wrong stack")
        nn.load_state_dict(q)
    p,b,ar,route,*_=load_stack(a.stack,a.seed)
    adj=adj.compiled();unary=unary.compiled();fn=gate.selector("recurrent")
    groups={};errors=[]
    values=lambda z:unpack(tuple(x[None] for x in z))[0]
    for i,((g,names,rows,refusal),k) in enumerate(zip(ds,ks)):
        x=equations(rows,names,adj,p,unary,b,ar,route,fn)
        stat=groups.setdefault(g,Counter());stat["n"]+=1;stat[x["status"]]+=1
        if refusal:
            good=(x["status"],x["stage"])==k and x["system"] is None
            if not good:errors.append(dict(case=i,group=g,phase="refusal",got=(x["status"],x["stage"]),expect=k))
        else:
            ex,panel,terminal=k
            v=[(values(s["value"]),[(j,values(t)) for j,t in s["trace"]]) for s in x["graph"] if s["value"] is not None]
            a0=x["explicit"]==ex;a1= v==panel
            a2=x["system"] is not None and compare(x["system"])==terminal
            stat["expanded_match"]+=int(a0);stat["side_trace_match"]+=int(a1);stat["solution_trace_match"]+=int(a2)
            good=a0 and a1 and a2
            if not good:errors.append(dict(case=i,group=g,phase=x["stage"],status=x["status"],
                         exact_expanded=a0,exact_side=a1,exact_matrix_trace=a2,
                         expected_states_per_side=[len(k[1]) for k in panel],states_per_side=[len(s["trace"]) for s in x["graph"]]))
        stat["complete"]+=int(good)
    atom(a.out,dict(seed=a.seed,seal=seal,weight_sha256=sha256(a.weights.read_bytes()).hexdigest(),
        results=groups,errors=errors,cpu_seconds=process_time()-tt))
    print(json.dumps(groups))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--threads",type=int,default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",type=Path);p.add_argument("--weights",type=Path);p.add_argument("--seal",action="store_true")
    a=p.parse_args();d=dataset();keys=[expected(c) for c in d]
    seal=dict(total=len(d),inputs=hash_doc(d),reference=hash_doc(keys))
    if a.seal:print(json.dumps(seal))
    elif any(q is None for q in (a.seed,a.out,a.weights)):p.error("seed/weights/out required")
    else:run(a,d,keys,seal)
