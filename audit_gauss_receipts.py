"""End-to-end paired control: reuse learned overflow writes versus reread the row."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter,process_time

import numpy as np
import torch

from audit_adaptive_rational_input import load_stack
from audit_learned_scaled_gauss import packed
from audit_width_receipt import synthetic
from audit_width_shadow import independent,stress
from learned_gauss_width_shadow import gauss_receipt,gauss_shadow,gauss_shadow_receipt
from learned_scaled_gauss import gauss
from pivot_risk_certificate import verify
from pivot_risk_experiment import source_seal,unit_first
from train_value_support_verifier import atom
from width_scheduler_experiment import HI,LO,VALID,outcome
from width_scheduler_data import cases as schedule_cases
from width_shadow_certificate import verify_shadow

MODES=("reactive","receipt")


def equal_arrays(a,b):
    return all(np.array_equal(v,w) for v,w in zip(a,b,strict=True))


def exact_wire(a,b):
    scalar=("status","width","rank","augmented_rank","pivot_columns","free_columns",
            "witness","failure","promotions","early_promotions","pivots")
    if any(a.get(k)!=b.get(k) for k in scalar):return False
    if len(a["records"])!=len(b["records"]) or len(a["arithmetic"])!=len(b["arithmetic"]):return False
    for u,v in zip(a["records"],b["records"],strict=True):
        if u[:3]!=v[:3] or not equal_arrays(u[3],v[3]):return False
    for u,v in zip(a["arithmetic"],b["arithmetic"],strict=True):
        if u[:3]!=v[:3] or not equal_arrays(u[3:5],v[3:5]) or len(u[5])!=len(v[5]):return False
        for p,q in zip(u[5],v[5],strict=True):
            if p[0]!=q[0] or not equal_arrays(p[1:],q[1:]):return False
    return outcome(a)==outcome(b)


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    _,b,ar,*_=load_stack(a.stack,a.seed)
    d=schedule_cases("held") if a.broad else synthetic();sha=None
    if a.broad and a.fixture:raise ValueError("keep broad and tailored cohorts separate")
    if a.fixture:
        more,sha=independent(a.fixture);d+=more
    c=process_time();sum0=defaultdict(Counter);notes=[]
    modes=MODES+("shadow","local_receipt") if a.local_study else MODES
    def run_case(v,m):
        if m=="reactive":return gauss(*v,b,ar,unit_first,promote_to=HI)
        if m=="receipt":return gauss_receipt(*v,b,ar,unit_first,cap=HI)
        if m=="shadow":return gauss_shadow(*v,b,ar,unit_first,cap=HI)
        return gauss_shadow_receipt(*v,b,ar,unit_first,cap=HI)
    _,_,x=stress()[-1];warm=packed(x,LO)
    for k in modes:run_case(warm,k)
    for j,(cid,f,rows) in enumerate(d):
        v=packed(rows,LO);d0={};ts=defaultdict(list)
        for rep in range(a.repeats):
            shift=(j+rep)%len(modes)
            order=modes[shift:]+modes[:shift]
            for n in order:
                t=perf_counter();s=run_case(v,n);ts[n].append(perf_counter()-t)
                if not rep:d0[n]=s
                elif (outcome(d0[n]),d0[n]["status"],d0[n]["calls"])!=(outcome(s),s["status"],s["calls"]):
                    raise ValueError("different arithmetic across repeats")
        exact=exact_wire(d0["reactive"],d0["receipt"])
        local=exact_wire(d0["shadow"],d0["local_receipt"]) if a.local_study else None
        pps={k:(verify_shadow(v,u,HI) if k in ("shadow","local_receipt") else verify(v,u)) for k,u in d0.items()}
        k0="promoted" if d0["reactive"]["promotions"] else "no_promotion"
        stats=[]
        for n,s in d0.items():
            proof=pps[n];x=sum0[k0]
            x["n_"+n]+=1;x["equivalent_"+n]+=int(exact if n in MODES else local);x["certified_"+n]+=int(proof["ok"])
            x["completed_"+n]+=int(proof["ok"] and s["status"] in VALID)
            x["calls_"+n]+=s["calls"];x["median_sum_"+n]+=median(ts[n])
            e=s.get("receipt_events",[])
            x["reused_"+n]+=sum(q.get("reused",0) for q in e)
            x["kept_narrow_"+n]+=sum(q["status"]=="ok" and q["store_width"]==LO for q in s.get("shadow_events",[]))
            x["different_final_vs_reactive_"+n]+=int(outcome(s)!=outcome(d0["reactive"]))
            stats.append(dict(mode=n,status=s["status"],certificate=proof,calls=s["calls"],seconds=ts[n],events=e,
                              local_events=s.get("shadow_events",[])))
        notes.append(dict(id=cid,family=f,promoted=k0=="promoted",trace_equivalent=exact,
                          local_trace_equivalent=local,policies=stats))
        print(json.dumps([cid,k0,exact,local,*[d0[n]["calls"] for n in modes]]),flush=True)
    atom(a.out,dict(seed=a.seed,seal=source_seal(d),fixture_sha=sha,repeats=a.repeats,
        results=sum0,details=notes,cpu_seconds=process_time()-c))
    print(json.dumps(sum0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,default=1);p.add_argument("--repeats",type=int,choices=(1,2,3,5),default=3)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--fixture",type=Path)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--local-study",action="store_true");p.add_argument("--broad",action="store_true");run(p.parse_args())
