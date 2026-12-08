"""Matched wide replay, same-input certificate replay, and fixed-width controls."""
import argparse
from collections import Counter
from fractions import Fraction as F
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import torch

from adaptive_system_width import adaptive
from audit_adaptive_rational_input import load_stack
from audit_learned_rational_input import hash_doc
from portable_optimizer import public_model
from train_discrete_linear_system import normalized,source,SystemGates
from train_signed_register_route import arrays

MODES=(("fixed16",16,16,False),("fixed24",24,24,False),("full",16,24,False),("prefix",16,24,True))


def data():
    r=Random(67724101);out=[]
    for i in range(20):
        while True:
            a,b,d,e=(r.randint(-3,3) for j in range(4))
            if a*e-b*d and (a and b and d and e):break
        x,y=(r.randint(-2,2) for j in range(2))
        q=(a,b,a*x+b*y,d,e,d*x+e*y)
        def add(group,q):
            if i%2:q=q[3:]+q[:3]
            if i%3==0:q=(q[1],q[0],q[2],q[4],q[3],q[5])
            out.append((group,tuple(map(F,q))))
        add("primitives",q)
        k,l=(r.randrange(238,412) for j in range(2))
        add("scaled_twins",tuple(a*b for a,b in zip(q,(k,k,k,l,l,l))))
    for i in range(16):
        k=r.randrange(302,740)
        q=(k,k-1,k+1,k-2,-(k+1),k-1)
        out.append(("coprime",tuple(map(F,q))))
    for i in range(12):
        a,b=(r.randrange(4600,5800) for j in range(2))
        q=(1,-a,0,0,1,b)
        out.append(("unrepresentable",tuple(map(F,q))))
        k=r.randrange(50000,60000);q=(k,k-1,1,k-1,k-2,1)
        out.append(("cancellable_beyond_width",tuple(map(F,q))))
    for i in range(16):
        k,l=(r.randrange(278,405) for j in range(2))
        q=(k,k,2*k,l,l,2*l+(i%2)) if i<12 else (0,0,i%2,0,0,0)
        out.append(("singular",tuple(map(F,q))))
    return out


def packed(q):
    cells=tuple((int(v<0),abs(v.numerator),v.denominator) for v in q)
    s,n,d,_=arrays(16,[(cells,())])
    return s[0],n[0],d[0]


def stack(seed,root):
    _,b,ar,*_=load_stack(root,seed)
    m=SystemGates().eval();w,c=public_model(root/f"neural-discrete-system-v1-{seed}-step420.npz")
    if c["seed"]!=seed:raise ValueError("seed mismatch")
    m.load_state_dict(w)
    return b,ar,*m.compiled()


def evaluate(rows,keys,math):
    group={}; work={};times=Counter();bad=[];preds={}
    for i,((suite,q),k) in enumerate(zip(rows,keys)):
        for name,start,end,prefix in MODES[i%4:]+MODES[:i%4]:
            t=perf_counter()
            z=adaptive(*packed(q),*math,initial=start,limit=end,reuse=prefix)
            times[name]+=perf_counter()-t
            retry=start!=end and k[0][1]=="overflow"
            truth=k[1] if start==24 or retry else k[0]
            r=normalized(z["result"]);hit=r==truth and (len(z["attempts"])==2)==retry
            slot=group.setdefault(suite,{}).setdefault(name,[0,0]);slot[0]+=int(hit);slot[1]+=1
            if not hit:bad.append([i,name,r[:2],truth[:2]])
            w=work.setdefault(name,Counter());w["minor_calls"]+=z["minor_calls"];w["reused_writes"]+=z["reused_writes"]
            w["retries"]+=int(retry);w["bounded_success"]+=int(isinstance(r[1],int))
            preds.setdefault(suite,{}).setdefault(name,Counter())[str(r[1])]+=1
    return dict(groups=group,errors=bad,work=work,durations=dict(times),final_states=preds)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",type=Path);p.add_argument("--seal",action="store_true");a=p.parse_args()
    rows=data();keys=[(source(q,16),source(q,24)) for _,q in rows]
    h=dict(n=len(rows),input_sha256=hash_doc(rows),ref_sha256=hash_doc(keys))
    if a.seal:print(json.dumps(h,indent=2))
    else:
        if a.out is None or a.seed is None:p.error("--seed and --out required")
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);c=process_time()
        r=dict(seal=h,seed=a.seed,**evaluate(rows,keys,stack(a.seed,a.stack)),cpu_seconds=process_time()-c)
        a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(a.out)
        print(json.dumps(r))
