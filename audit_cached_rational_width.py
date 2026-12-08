"""Matched fixed-wide, full retry, and certifying retry with graph re-use."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import ideal,actual,load_stack
from cached_rational_width import solve_cached
from audit_learned_rational_input import hash_doc


def inputs():
    r=Random(161118)
    data=[]
    for i in range(72):
        a,b,c,d,e=(r.randint(2,7) for _ in range(5))
        l=f"(({a}+{b})-(x+{d}))/({c}+{e})+({c}-{b})"
        v=r.randint(2,99) if i<54 else r.randint(14500,22500)
        w=f"({v}-({a}+{e}))+(({b}+{a})-({b}+{a}))"
        data.append(("ordinary" if i<54 else "terminal_overflow",l+"="+w if i%2==0 else w+"="+l))
    for i in range(24):
        lo=r.randint(16000,22000)
        a,b,c=(r.randint(5,9),r.randint(1,8),r.randint(1,8))
        l=f"(({lo}*{a})*x+{b})-{c}"
        h=f"({a}+{b})/({c}+{a})+({a}-{b})"
        data.append(("first_side_overflow" if i%2==0 else "second_side_overflow",l+"="+h if i%2==0 else h+"="+l))
    for i in range(12):
        lo=r.randint(51000,60000)
        z=f"x*{lo}*{lo}" if i%3==0 else ("x*x" if i%3==1 else "1/(x-x)")
        data.append(("refused","(4+5)/(1+2)-x="+z if i%2 else z+"=(4+5)/(1+2)-x"))
    return data


def eval_modes(all_cases,oracle,stack):
    subsets={}
    stats=Counter()
    error=[]
    modes=("fixed20","full_retry","reuse_retry")
    parse=lambda q,name: solve_cached(q,*stack,start=(20 if name=="fixed20" else 16),limit=20,reuse=(name=="reuse_retry"))
    for i,((group,eq),(short,long)) in enumerate(zip(all_cases,oracle)):
        if group not in subsets:subsets[group]={m:[] for m in modes}
        before={}
        for m in modes[i%3:]+modes[:i%3]:
            st=perf_counter()
            z=parse(eq,m)
            subsets[group][m].append(perf_counter()-st)
            for k,v in z["work"].items():stats[m+"."+k]+=v
            before[m]=z["attempts"]
            if actual(z)!=long:error.append([i,m,"certificate"])
            if m!="fixed20" and (len(z["attempts"])==2)!=(short[1] in (-3,"overflow")):
                error.append([i,m,"attempt"])
        if before["full_retry"]!=before["reuse_retry"]:
            error.append([i,"reuse_retry","different retry decision"])
    times={m:sum(sum(v[m]) for v in subsets.values()) for m in modes}
    by={k:{m:{"median":median(v[m]),"sum":sum(v[m]),"count":len(v[m])} for m in modes} for k,v in subsets.items()}
    return dict(group_latency=by,durations_seconds=times,work=dict(stats),errors=error)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",type=Path);p.add_argument("--seal",action="store_true");a=p.parse_args()
    data=inputs();answers=[(ideal(e,16,None),ideal(e,20,None)) for _,e in data]
    seal=dict(n=len(data),inputs=hash_doc(data),references=hash_doc(answers))
    if a.seal:print(json.dumps(seal,indent=2))
    else:
        if a.seed is None or a.out is None:p.error("--seed and --out required")
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);t=process_time()
        r=dict(seed=a.seed,seal=seal,**eval_modes(data,answers,load_stack(a.stack,a.seed)),cpu_seconds=process_time()-t)
        a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(a.out)
        print(json.dumps(r))
