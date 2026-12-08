"""Fresh 7/8-variable formula parsing, learned affine writes and exact solver audits."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_gauss_receipts import exact_wire
from audit_learned_rational_input import hash_doc
from audit_learned_scaled_gauss import packed,unpack
from audit_learned_scaled_gauss_raw import expected
from audit_width8_transfer import normalized_certificate
from learned_scaled_gauss_raw import equations
from portable_optimizer import public_model
from scaled_pivot_controller import PivotModel
from train_math_adjacency import Adjacency
from train_unary_rational import SignRole
from train_value_support_verifier import atom


def fresh():
    r=Random(161331841)
    rows=[]
    for n in (7,8):
        names="wxyzabcd"[:n]
        for i in range(8):
            values=[r.randrange(-3,5) for _ in names];expr=[]
            for j,x in enumerate(names):
                y=names[(j+1)%n];z=names[(j+2)%n];p=r.randrange(2,8);q=r.randrange(1,6)
                c=r.randrange(1,4);d=r.randrange(2,8);k=r.randrange(1,6)
                raw=f"{p}({x}+{k})+{q}{y}-{c}{z}"
                goal=p*(values[j]+k)+q*values[(j+1)%n]-c*values[(j+2)%n]
                if i%3==0:
                    left=f"({raw})/{d}";right=f"({goal})/{d}"
                elif i%3==1:
                    left=f"{raw}+{q}{z}";right=f"({goal})+{q}{z}"
                else:
                    left=f"{q}{y}+{p}({x}+{k})";right=f"{c}{z}+({goal})"
                if (i+j)%3==1:left,right=right,left
                expr.append(f"{left}={right}")
            if i==6:expr[-1]=expr[0]
            if i==7:
                a,b=expr[0].split("=");expr[-1]=a+"=("+b+")+1"
            r.shuffle(expr)
            rows.append((f"formula{n}",names,tuple(expr),None))
        # First two equations target known 24-bit transient vs >30-bit
        # arithmetic, not necessarily an unrepresentable answer.
        for k,m,old,name in ((4096,4097,16777210,"transient"),(65536,65537,16777210,"cap_stop")):
            a=(f"{names[0]}+{k}{names[1]}=1",f"{m}{names[0]}+{old}{names[1]}={m}")
            b=tuple(f"{x}={i-1}" for i,x in enumerate(names[2:],2))
            rows.append((name,names,a+b,None))
    names="wxyzabcd";tail=tuple(f"{c}=2" for c in names[1:])
    for e,k in (("w*q=1",("unknown_variable",(0,"notation"))),
                ("w*x=1",("nonlinear_product",(0,"left"))),
                ("w/(x-x)=1",("zero_divisor",(0,"left"))),
                ("wd=2",("ambiguous_adjacency",(0,"notation"))),
                ("w=(3",("incomplete",(0,"right")))):
        rows.append(("unsafe_or_malformed",names,(e,*tail),k))
    return rows


def vals(z):
    return unpack(tuple(x[None] for x in z))[0]


def typed_ref(panel):
    p=[]
    for (a,q),(b,r) in zip(panel[::2],panel[1::2],strict=True):
        p.append(tuple(s-t for s,t in zip(a[:-1],b[:-1]))+(b[-1]-a[-1],))
    return tuple(p)


def measured_row_trace(row):
    ids=[int(e[1]) for e in row]
    if ids!=list(range(len(row))) or any(int(e[0])!=0 for e in row):raise ValueError("malformed row tape")
    import numpy as np
    return vals((np.asarray([v[2] for v in row]),np.asarray([v[3] for v in row]),np.asarray([v[4] for v in row])))


def run(a,d,k,seals):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    root=a.stack;gate=PivotModel().eval();adj=Adjacency().eval();unary=SignRole().eval()
    paths=(root/f"neural-pivot-scale-v2-{a.seed}-recurrent-step520.npz",
           root/f"neural-math-adjacency-v1-{a.seed}-step440.npz",root/f"neural-unary-rational-v1-{a.seed}-step400.npz")
    for m,p in zip((gate,adj,unary),paths,strict=True):
        w,c=public_model(p)
        if c["seed"]!=a.seed:raise ValueError("checkpoint seed mismatch")
        m.load_state_dict(w)
    parser,b,ar,route,*_=load_stack(root,a.seed)
    x,y=adj.compiled(),unary.compiled();choose=gate.selector("recurrent")
    res={};tr=[];c=process_time()
    for i,((g,names,src,refusal),key) in enumerate(zip(d,k,strict=True)):
        z=equations(src,names,x,parser,y,b,ar,route,choose,max_size=8,promote_to=30,use_receipts=True)
        q=res.setdefault(g,Counter());q["n"]+=1;q[z["status"]]+=1
        rec=dict(id=i,family=g,dimension=len(names),status=z["status"],stage=z["stage"])
        if refusal is not None:
            matched=(z["status"],z["stage"])==key and z["system"] is None
            q["correct_refusal"]+=int(matched);rec["matched_refusal"]=matched
        else:
            ex,phases,gold=key
            trace=[(vals(t["value"]),[(i,vals(branch)) for i,branch in t["trace"]]) for t in z["graph"] if t["value"] is not None]
            matrices=typed_ref(phases)
            check=(z["explicit"]==ex and trace==phases and tuple(measured_row_trace(x) for x in z["row_trace"])==matrices)
            sy=z["system"]
            if sy is not None and check:
                p,math=normalized_certificate(packed(matrices,24),sy,gold)
                rec["calls"]=sy["calls"];rec["pivots"]=sy["pivots"]
            else:p=dict(ok=False,diagnostic="side/row did not match independent AST");math=False
            q["source_trace_exact"]+=int(check);q["certified_typed_path"]+=int(p["ok"]);q["exact_solutions"]+=int(math)
            q["honest_typed_refusal"]+=int(p.get("certificate")=="bounded_refusal")
            rec.update(source_exact=check,typed_certificate=p,exact=math)
        tr.append(rec);print(json.dumps([i,g,z["status"],rec.get("exact",rec.get("matched_refusal"))]),flush=True)
    atom(a.out,dict(seed=a.seed,seal=seals,weights={p.name:sha256(p.read_bytes()).hexdigest() for p in paths},
        results=res,details=tr,cpu_seconds=process_time()-c))
    print(json.dumps(res))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83),default=37);p.add_argument("--threads",type=int,default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--out",type=Path);p.add_argument("--seal",action="store_true")
    a=p.parse_args();d=fresh();k=[expected(row) for row in d]
    h=dict(n=len(d),formulas=hash_doc(d),targets=hash_doc(k))
    if a.seal:print(json.dumps(h))
    elif a.out:run(a,d,k,h)
    else:p.error("--out required")
