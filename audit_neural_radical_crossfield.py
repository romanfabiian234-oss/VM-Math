"""Checks exact cross-radicand order, including ties and independent near comparisons."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from experimental_neural_radical_interval import pack_bound
from learned_radical_crossfield import compare_crossfields
from learned_radical_field import RadicalField
from train_value_support_verifier import atom
from vm_neural_inequality_oracle import _compare,_cut


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    _,b,ar,*_=load_stack(a.stack,a.seed);src=a.fixture.read_bytes();seal=sha256(src).hexdigest()
    if seal!="184502a3d2011f3c61236e58fafa87ab401668421dd4813bdaa5e335c8624dd4":raise ValueError("panel changed")
    rows=json.loads(src);m=defaultdict(Counter);details=[];t=process_time()
    for i,d in enumerate(rows):
        lr=[dict(zip(("p","q","d"),d[n],strict=True)) for n in ("left","right")]
        if _compare(*map(_cut,lr))!=d["sign"]:raise ValueError("different independent sign "+d["id"])
        record={}
        for w in ((24,30) if i%2==0 else (30,24)):
            l,r=([pack_bound(q,w) for q in d[key]] for key in ("left","right"))
            df,ef=(RadicalField(x,b,ar,fast=True) for x in (l[2],r[2]))
            begun=perf_counter();z=compare_crossfields(tuple(l[:2]),df,tuple(r[:2]),ef);sec=perf_counter()-begun
            hit=z["status"]=="ok" and z["sign"]==d["sign"]
            bad=z["status"]=="ok" and not hit
            if (z["status"]=="refused")!=(z["sign"] is None):raise ValueError("comparison leaked a partial sign")
            m[str(w)].update(n=1,exact=int(hit),refusal=int(z["status"]=="refused"),wrong=int(bad),
                exact_ties=int(hit and d["sign"]==0),calls=z["calls"],products=z.get("comparison_products",0),wall=sec)
            record[str(w)]=dict(**z,exact=hit,seconds=sec)
        details.append(dict(id=d["id"],gold=d["sign"],modes=record))
        print(json.dumps([d["id"],record["24"]["status"],record["30"]["status"]]),flush=True)
    out=dict(seed=a.seed,fixture_sha=seal,results=m,details=details,cpu_seconds=process_time()-t)
    atom(a.out,out);print(json.dumps(m))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--threads",type=int,default=1)
    p.add_argument("--seed",type=int,choices=(37,83),default=37);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    for x in ("fixture","out"):p.add_argument("--"+x,type=Path,required=True)
    audit(p.parse_args())
