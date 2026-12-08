"""Sealed exact reference for transient-wide integer minor fusion."""
import argparse
from collections import Counter
from fractions import Fraction as F
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import torch

from adaptive_system_width import pad
from audit_adaptive_system_width import packed,stack
from audit_learned_rational_input import hash_doc
from discrete_linear_system import jvp
from fused_learned_system import fused_minors
from train_discrete_linear_system import normalized,source,UNIQUE


def cases():
    r=Random(112430971);items=[]
    for i in range(32):
        k=r.randint(50000,60000);a=k;b=k-1;d=k-1;e=k-2
        x=r.choice((-7,-5,-2,1,2,4,6));y=-x
        q=(a,b,a*x+b*y,d,e,d*x+e*y)
        if i%2:q=q[3:]+q[:3]
        if i%3==0:q=(q[1],q[0],q[2],q[4],q[3],q[5])
        if i%5==0:q=tuple(-v for v in q[:3])+q[3:]
        items.append(("large_cancel_unique",tuple(map(F,q))))
    for i in range(16):
        k=r.randrange(50110,59000);q=(k,k-1,1,k,k-1,1+i%2)
        if i%2:q=q[3:]+q[:3]
        items.append(("large_cancel_rank",tuple(map(F,q))))
    for i in range(16):
        a,b=(r.randrange(4800,6600) for j in range(2));q=(1,-a,0,0,1,b)
        items.append(("true_overflow",tuple(map(F,q))))
    for i in range(16):
        a,b,c,d=(r.randint(-40,40) for j in range(4))
        q=(a,b,r.randrange(-50,51),c,d,r.randrange(-50,51))
        items.append(("ordinary_signed",tuple(map(F,q))))
    for i in range(12):
        a,b=(r.randint(30000,55000) for j in range(2))
        q=(a,b,a,0,b,b)
        items.append(("noncancel_large_minor",tuple(map(F,q))))
    for i in range(12):
        a,b=(r.randint(5,15) for _ in range(2))
        q=(F(1,a),F(-b,5),F(-3,2),F(2,a),F(1,b),F(3,8))
        items.append(("rational_control",q))
    for q in ((0,0,0,0,0,0),(0,0,1,0,0,0),(2,1,5,2,1,5),(1,1,0,1,1,1)):
        items.append(("zero_and_line",tuple(map(F,q))))
    return items


def score(data,keys,param):
    err=[];groups={};time=Counter();overall={}
    for i,((g,q),outcomes) in enumerate(zip(data,keys)):
        s,n,d=packed(q)
        cases=((16,"prior",jvp),(16,"fused",fused_minors),(24,"prior",jvp),(24,"fused",fused_minors))
        for ix in tuple(range(i%4,4))+tuple(range(i%4)):
            width,name,f=cases[ix]
            t=perf_counter();res=normalized(f(s,pad(n,width),pad(d,width),*param))
            mode=f"{width}/{name}";time[mode]+=perf_counter()-t
            hit=res==outcomes[ix]
            if not hit:err.append([i,mode,res[:2],outcomes[ix][:2]])
            x=groups.setdefault(g,{}).setdefault(mode,Counter())
            x["n"]+=1;x["exact"]+=int(hit);x[str(res[1])]+=1
            overall.setdefault(mode,Counter())[str(res[1])]+=1
    return dict(groups=groups,overall=overall,errors=err,wall_seconds_by_mode=time)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",type=Path);p.add_argument("--seal",action="store_true");a=p.parse_args()
    data=cases();key=[tuple(source(y,w,fused=use and all(q.denominator==1 for q in y))
              for w,use in ((16,False),(16,True),(24,False),(24,True))) for _,y in data]
    h=dict(n=len(data),input_sha256=hash_doc(data),ref_sha256=hash_doc(key))
    if a.seal:print(json.dumps(h,indent=2))
    else:
        if a.seed is None or a.out is None:p.error("--seed and --out required")
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);c=process_time()
        r=dict(seed=a.seed,seal=h,**score(data,key,stack(a.seed,a.stack)),cpu_seconds=process_time()-c)
        a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp");tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(a.out)
        print(json.dumps(r))
