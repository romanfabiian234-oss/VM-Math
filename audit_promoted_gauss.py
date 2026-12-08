"""Matched 8→16 in-place widening, a full replay, and fixed-16 execution."""
import argparse
from collections import Counter
from fractions import Fraction as F
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_fraction_free_gauss import actual,exact_against
from audit_learned_rational_input import hash_doc
from fraction_free_gauss import fraction_free
from portable_optimizer import public_model
from train_gauss_three import GaussGates,arrs,determinant


def cases():
    r=Random(7405711);rows=[]
    def put(k,m):rows.append((k,tuple(tuple(map(F,i)) for i in m)))
    for i in range(52):
        while True:
            m=[tuple(r.randint(-19,19) for j in range(3)) for t in range(3)]
            if determinant(m):break
        ans=(r.randint(-4,4),r.randint(-3,3),r.randint(-3,3))
        q=tuple(x+(sum(a*b for a,b in zip(x,ans)),) for x in m)
        if i%2:q=q[2:]+q[:2]
        put("stress",q)
    for i in range(20):
        a,b=(r.randrange(-4,5) for k in range(2))
        put("small",((1,a,b,1+a+b),(0,1,a,1+a),(0,0,1,1)))
    for i in range(16):
        a,b,c=(r.randrange(45,57) for k in range(3))
        put("true_beyond16",((1,-a,0,0),(0,1,-b,0),(0,0,1,c)))
    for i in range(12):
        x=r.randrange(39,65);y=r.randrange(-12,12);z=r.randrange(-30,30)
        a=(x,y,z,x+y+z)
        b=(2*x,2*y,2*z,2*(x+y+z)+i%2)
        c=(1,1,-1,1)
        put("dependent",(a,b,c))
    return rows


def test(rows,refs,p):
    errs=[];time=Counter();work={};suites={}
    for i,((g,a),(before,after)) in enumerate(zip(rows,refs)):
        x,y=arrs(a,8),arrs(a,16)
        hh=before[1]
        expected=[]
        if hh[0]=="overflow":
            col,phase,row,*_=hh[3]
            expected=[(phase,col,row,8,16)]
        mods=("fixed16","full_replay","dynamic")
        for k in mods[i%3:]+mods[:i%3]:
            st=perf_counter()
            if k=="fixed16":r=fraction_free(*y,*p)
            elif k=="full_replay":
                first=fraction_free(*x,*p)
                r=fraction_free(*y,*p) if first["trace"]["status"]=="overflow" else first
            else:r=fraction_free(*x,*p,promote_to=16)
            xw=work.setdefault(k,Counter())
            xw["trace_ops"]+=r["trace"]["calls"]+(first["trace"]["calls"] if k=="full_replay" and first is not r else 0)
            xw["promotions"]+=len(r["trace"]["promotions"]) if k=="dynamic" else int(k=="full_replay" and first is not r)
            time[k]+=perf_counter()-st
            outcome=actual(r)
            ok=outcome==after and (k!="dynamic" or r["trace"]["promotions"]==expected)
            bucket=suites.setdefault(g,{}).setdefault(k,Counter())
            bucket["n"]+=1;bucket["exact"]+=int(ok);bucket["bounded"]+=int(isinstance(r["trace"]["status"],int))
            if not ok:errs.append([i,k,outcome[1][0],after[1][0],r["trace"]["promotions"],expected])
    return dict(errors=errs,groups=suites,elapsed=time,work=work)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--threads",type=int,default=1)
    p.add_argument("--out",type=Path);p.add_argument("--seal",action="store_true");a=p.parse_args()
    data=cases();ref=[(exact_against(q,8,True),exact_against(q,16,True)) for _,q in data]
    s=dict(n=len(data),inputs=hash_doc(data),references=hash_doc(ref))
    if a.seal:print(json.dumps(s,indent=2))
    else:
        if a.seed is None or a.out is None:p.error("--seed and --out required")
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);t=process_time()
        f=GaussGates().eval();f.load_state_dict(public_model(a.stack/f"neural-gauss-three-v1-unit_first-{a.seed}-step520.npz")[0])
        _,b,ar,*_=load_stack(a.stack,a.seed)
        r=dict(seed=a.seed,seal=s,**test(data,ref,(b,ar,*f.compiled())),cpu_seconds=process_time()-t)
        a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(a.out)
        print(json.dumps(r))
