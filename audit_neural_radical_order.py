"""Exact signed comparisons of bounded quadratic-field registers."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from audit_adaptive_rational_input import load_stack
from learned_radical_field import RadicalField
from learned_radical_order import sign
from train_value_support_verifier import atom


def register(raw,width):
    q=Fraction(raw);n,d=(abs(q.numerator),q.denominator)
    if max(n.bit_length(),d.bit_length())>width:raise ValueError("too-wide input fixture")
    return int(q<0),*(np.array([int(x) for x in f"{v:0{width}b}"],np.uint8) for v in (n,d))


def exact(u,v,d):
    u,v,d=map(Fraction,(u,v,d))
    r=lambda x:(x>0)-(x<0)
    if not u:return r(v)
    if not v or r(u)==r(v):return r(u)
    o=r(u*u-v*v*d)
    if not o:raise ValueError("square or invalid field")
    return r(u) if o>0 else r(v)


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    _,b,ar,*_=load_stack(a.stack,a.seed)
    src=a.fixture.read_bytes();rows=json.loads(src);counts=defaultdict(Counter);items=[];t=process_time()
    for j,row in enumerate(rows):
        ref=row["sign"]
        if exact(row["u"],row["v"],row["d"])!=ref:raise ValueError("bad independent sign label")
        for w in ((24,30) if j%2==0 else (30,24)):
            field=RadicalField(register(row["d"],w),b,ar,fast=True)
            pair=tuple(register(row[k],w) for k in ("u","v"));z={}
            modes=("fallback","wide") if a.wide else ("squares","ratio","fallback")
            for key in modes[j%len(modes):]+modes[:j%len(modes)]:
                t0=perf_counter();res=sign(field,pair,mode=key);elapsed=perf_counter()-t0
                good=res["status"]=="ok" and res["sign"]==ref
                bad=res["status"]=="ok" and not good
                if bad or res["status"]=="refused" and res["sign"] is not None:raise ValueError("false or leaked sign")
                counts[f"{w}/{key}"].update(n=1,exact=int(good),refused=int(res["status"]=="refused"),
                      wall=elapsed,calls=res["calls"],comparison_products=res["comparison_products"])
                z[key]=dict(result=res,exact=good,seconds=elapsed)
            before,after=("fallback","wide") if a.wide else ("squares","fallback")
            counts[f"{w}/comparison"].update(gained=int(z[after]["exact"] and not z[before]["exact"]),
                                            lost=int(z[before]["exact"] and not z[after]["exact"]))
            items.append(dict(id=row["id"],width=w,expected=ref,modes=z))
    out=dict(seed=a.seed,fixture_sha=sha256(src).hexdigest(),results=counts,details=items,cpu_seconds=process_time()-t)
    atom(a.out,out);print(json.dumps(counts))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--threads",type=int,default=1)
    p.add_argument("--wide",action="store_true")
    p.add_argument("--seed",type=int,choices=(37,83),default=37);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    for k in ("fixture","out"):p.add_argument("--"+k,type=Path,required=True)
    audit(p.parse_args())
