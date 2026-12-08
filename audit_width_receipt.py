"""Measure real single-row receipt reuse against narrow-then-wide replay."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter,process_time

import numpy as np
import torch

from adaptive_system_width import pad
from audit_adaptive_rational_input import load_stack
from audit_learned_scaled_gauss import packed
from audit_width_shadow import independent,stress
from four_op_register_runtime import execute
from learned_scaled_gauss import gauss
from pivot_risk_certificate import verify
from pivot_risk_experiment import source_seal,unit_first
from train_value_support_verifier import atom
from width_receipt_kernel import execute_receipt

LO=24
HI=30


def synthetic():
    rows=[r for r in stress() if r[0].endswith("/0")]
    return rows


def dispatch(out):
    # Keep the previous arithmetic dispatch accounting; measurements use
    # valid plans and separately reject any non-width fault.
    return sum(len(q[1]) for q in out[5])+int((out[3]!=1).sum())


def replay(o,p,b,ar):
    n=execute(*o,p,b,ar,trace=True)
    total=dispatch(n)
    width=LO
    if np.isin(n[3],(-3,1)).all() and (n[3]==-3).any():
        args=o[0],pad(o[1],HI),pad(o[2],HI)
        n=execute(*args,p,b,ar,trace=True)
        total+=dispatch(n);width=HI
    return dict(value=n[:3],codes=n[3],stages=n[4],width=width,attempted_lanes=total)


def integer(x):
    return sum(int(v)<<(len(x)-1-i) for i,v in enumerate(x))


def scalar(s,n,d):
    return Q((-1 if s else 1)*integer(n),integer(d))


def intended(oper,phase,w):
    s,n,d=oper
    for i in range(len(s)):
        q=[scalar(a,b,c) for a,b,c in zip(s[i],n[i],d[i],strict=True)]
        values=[q[0]/q[1]] if phase=="normalize" else [q[1]*q[2],q[0]-q[1]*q[2]]
        fail=next((i for i,x in enumerate(values)
                if max(abs(x.numerator).bit_length(),x.denominator.bit_length())>w),-1)
        yield (1,-1,values[-1]) if fail==-1 else (-3,fail,None)


def canonical_check(x,phase,out):
    for i,(c,k,v) in enumerate(intended(x,phase,out["width"])):
        if (c,k)!=(int(out["codes"][i]),int(out["stages"][i])):return False
        if c==1:
            if scalar(*(a[i] for a in out["value"]))!=v:return False
        elif any(np.any(a[i]!=0) for a in out["value"]):return False
    return True


def equality(a,b):
    return (a["width"]==b["width"] and np.array_equal(a["codes"],b["codes"])
            and np.array_equal(a["stages"],b["stages"])
            and all(np.array_equal(x,y) for x,y in zip(a["value"],b["value"],strict=True)))


def first_inputs(d,b,ar):
    q=[]
    for cid,f,rows in d:
        args=packed(rows,LO);seen={}
        def observe(phase,col,row,w,s,n,d,codes):
            if w==LO:
                label="overflow" if (codes==-3).any() else "fits"
                if label not in seen:seen[label]=(phase,col,row,tuple(a.copy() for a in (s,n,d)))
        z=gauss(*args,b,ar,unit_first,promote_to=HI,operation_observer=observe)
        if verify(args,z)["ok"] is not True:raise ValueError("probe source is not certified")
        if "overflow" in seen:q.append((cid,f,"overflow_before_replay",seen["overflow"]))
        elif "fits" in seen:q.append((cid,f,"fits_without_replay",seen["fits"]))
    return q


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    cases0=synthetic();ext=None
    if a.fixture is not None:
        e,ext=independent(a.fixture);cases0+=e
    _,b,ar,*_=load_stack(a.stack,a.seed)
    c=process_time();probes=first_inputs(cases0,b,ar);totals=defaultdict(Counter);details=[]
    if len(probes)!=len(cases0):raise ValueError("some cases have no eligible marked operation")
    for si,(i,f,g,(phase,col,row,o)) in enumerate(probes):
        plan=((3,0,1),) if phase=="normalize" else ((2,1,2),(1,0,3))
        x=np.repeat(np.asarray(plan,dtype=np.int16)[None],len(o[0]),axis=0)
        call=lambda which: replay(o,x,b,ar) if which=="full_replay" else execute_receipt(*o,x,b,ar,cap=HI)
        for mode in ("full_replay","receipt"):call(mode)
        rows={}
        for rep in range(a.repeats):
            order=("full_replay","receipt") if (rep+si)%2==0 else ("receipt","full_replay")
            for mode in order:
                t=perf_counter();res=call(mode);dt=perf_counter()-t
                if mode in rows:
                    if not equality(rows[mode][0],res):raise ValueError("nonreproducible receipt")
                    rows[mode][1].append(dt)
                else:rows[mode]=(res,[dt])
        replay0,receipt0=rows["full_replay"][0],rows["receipt"][0]
        same=equality(replay0,receipt0);both_exact=canonical_check(o,phase,replay0) and canonical_check(o,phase,receipt0)
        if not both_exact or not same:
            print(json.dumps([i,phase,"MISMATCH",replay0["codes"].tolist(),receipt0["codes"].tolist()]),flush=True)
        v=dict(id=i,family=f,route=g,phase=phase,column=col,row=row,equal=same,exact=both_exact)
        for mode,(u,ts) in rows.items():
            record=dict(width=u["width"],actual_attempted_lanes=int(u["attempted_lanes"]),
                        reused=int(u.get("reused",0)),fallback=bool(u.get("fallback",False)),
                        seconds=ts,status=[int(z) for z in u["codes"]])
            totals[g]["n_"+mode]+=1
            totals[g]["exact_"+mode]+=int(same and both_exact)
            totals[g]["calls_"+mode]+=record["actual_attempted_lanes"]
            totals[g]["sum_medians_"+mode]+=median(ts)
            totals[g]["fallback_"+mode]+=int(record["fallback"])
            v[mode]=record
        details.append(v);print(json.dumps([i,same,both_exact]),flush=True)
    atom(a.out,dict(seed=a.seed,seal=source_seal(cases0),fixture_sha=ext,results=totals,details=details,
        repeats=a.repeats,cpu_seconds=process_time()-c))
    print(json.dumps(totals))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,default=1);p.add_argument("--repeats",type=int,choices=(3,5,7),default=5)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--fixture",type=Path)
    p.add_argument("--out",type=Path,required=True);run(p.parse_args())
