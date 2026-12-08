"""Check that bit-native primitive-row preprocessing preserves every equation."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from math import gcd
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from audit_adaptive_rational_input import load_stack
from audit_learned_scaled_gauss import packed,reference,unpack
from audit_width8_transfer import authored
from learned_gauss_width_shadow import gauss_receipt
from learned_primitive_rows import primitive_rows
from pivot_risk_certificate import verify
from pivot_risk_experiment import admitted,source_seal,unit_first
from train_value_support_verifier import atom
from width8_data import cases as wider
from width8_order_held import cases as hard


def test_panel(path):
    a,b=authored(path)
    d=[q for q in hard() if not q[0].endswith("-cols")]
    # Distinct low-width/control and near-width parents, independent of
    # candidate outcomes (not selected because preprocessing helped).
    e=[q for q in wider() if not q[0].endswith("-perm") and q[1] in
       ("fraction_sparse","fraction_dense","near_27","beyond_36")]
    return d+e+a,b


def certify_rows(x,y):
    p,q=unpack(x),unpack(y);records=[]
    for i,(a,b) in enumerate(zip(p,q,strict=True)):
        ix=next((k for k,v in enumerate(a) if v),None)
        scale=b[ix]/a[ix] if ix is not None else 1
        valid=(scale>0 and all(v*scale==w for v,w in zip(a,b,strict=True)))
        d=0
        for c in b:
            if c.denominator==1:d=gcd(d,abs(c.numerator))
        primitive=all(c.denominator==1 for c in b) and d in (0,1)
        records.append(dict(row=i,equivalent=valid,changed=a!=b,primitive=primitive,
             scale=str(scale),old_size=max(len(str(r)) for r in a),new_size=max(len(str(r)) for r in b)))
    return records


def restored_matches(m,z):
    if z["status"] not in ("infinite","unique"):return True
    f=unpack(z["final"]);v=[0]*(len(m))
    for i,p in enumerate(z["pivot_columns"]):v[p]=f[i][-1]
    return all(sum(a*b for a,b in zip(row[:-1],v,strict=True))==row[-1] for row in m)


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    d,sha=test_panel(a.fixture)
    _,b,ar,*_=load_stack(a.stack,a.seed);t=process_time()
    counts=defaultdict(Counter);families=defaultdict(lambda:defaultdict(Counter));detail=[]
    for j,(i,g,m) in enumerate(d):
        x=packed(m,24);expect=reference(m)
        if not admitted(m,24):raise ValueError("invalid input width")
        order=("baseline","primitive") if j%2==0 else ("primitive","baseline")
        d0={};pre=None;valid_rows=[]
        for mode in order:
            t0=perf_counter();arg=x
            if mode=="primitive":
                pre=primitive_rows(*x,b,max_size=8)
                arg=pre["registers"]
                if arg is None:raise ValueError("valid source unexpectedly rejected during preprocessing")
            z=gauss_receipt(*arg,b,ar,unit_first,max_size=8,cap=30)
            dt=perf_counter()-t0
            proof=verify(arg,z,max_size=8)
            if mode=="primitive":
                valid_rows=certify_rows(x,arg)
                good=all(u["equivalent"] and (not u["changed"] or u["primitive"]) for u in valid_rows)
            else:good=True
            exact=bool(good and proof["ok"] and z["status"]==expect[0] and restored_matches(m,z))
            pp=dict(solved=exact,certified=bool(good and proof["ok"]),status=z["status"],
                    calls=z["calls"],wall=dt,first_failure=z["failure"],diagnostic=proof.get("diagnostic"))
            d0[mode]=pp
            for q in (counts[mode],families[g][mode]):
                q["n"]+=1;q["exact"]+=int(exact);q["certified"]+=int(pp["certified"]);q["calls"]+=z["calls"]
                q["total_wall"]+=dt;q["uncertified_output"]+=int(z["status"] in ("unique","none","infinite") and not exact)
        for mode,q in d0.items():
            z=counts[mode];z["joint_success"]+=int(all(j["solved"] for j in d0.values()))
            if all(j["solved"] for j in d0.values()):z["joint_calls"]+=q["calls"]
        if d0["primitive"]["solved"] and not d0["baseline"]["solved"]:counts["primitive"]["gains"]+=1
        if d0["baseline"]["solved"] and not d0["primitive"]["solved"]:counts["primitive"]["losses"]+=1
        detail.append(dict(id=i,family=g,expected=expect[0],policies=d0,row_certificates=valid_rows,
                           preprocessing=pre.get("counts",{}) if pre else {}))
        print(json.dumps([i,d0["baseline"]["status"],d0["primitive"]["status"],sum(x["changed"] for x in valid_rows)]),flush=True)
    atom(a.out,dict(seed=a.seed,seal=source_seal(d),independent_sha=sha,results=counts,by_family=families,
        details=detail,cpu_seconds=process_time()-t))
    print(json.dumps(counts))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--threads",type=int,default=1);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    for x in ("out","fixture"):p.add_argument("--"+x,type=Path,required=True)
    run(p.parse_args())
