"""Compare bounded full replay, fixed-wide execution and atomic step-only retry."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_learned_rational_input import hash_doc
from audit_learned_scaled_gauss import compare,packed,records,reference
from learned_scaled_gauss import gauss
from portable_optimizer import public_model
from scaled_pivot_controller import PivotModel
from train_value_support_verifier import atom


def examples():
    def make(n,a,c,group,lo,hi):
        rows=[[0]*(n+1) for _ in range(n)]
        rows[0][:2]=[1,a];rows[1][:2]=[c,0]
        rows[0][-1],rows[1][-1]=a,c
        for i in range(2,n):rows[i][i]=1;rows[i][-1]=i-1
        return group,tuple(tuple(map(Q,s)) for s in rows),lo,hi
    out=[make(4,m,m-1,"rescue" if m>25 else "already_fits",8,24) for m in (7,9,13,23,55,99)]
    out.extend(make(5,m,m-2,"rescue",10,26) for m in (51,127,210))
    out.extend(make(4,m,m-1,"still_outside",8,12) for m in (89,100))
    out.append(("known_failure_diagnostic",records(None)[0][62][1],24,30))
    return out


def run(a,ds,h):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);c=process_time()
    _,b,ar,*_=load_stack(a.stack,a.seed)
    st,k=public_model(a.weights);gate=PivotModel().eval()
    if (k.get("seed"),k.get("mode"))!=(a.seed,"recurrent"):raise ValueError("wrong pivot checkpoint")
    gate.load_state_dict(st);sel=gate.selector("recurrent")
    groups={};notes=[]
    for i,(f,q,lo,hi) in enumerate(ds):
        variants={}
        def compute(bits,cap=None):return gauss(*packed(q,bits),b,ar,sel,promote_to=cap)
        for key,lo0,cap in (("low",lo,None),("wide",hi,None),("promote_operation",lo,hi)):
            t=perf_counter();z=compute(lo0,cap);variants[key]=(z,z["calls"],perf_counter()-t)
        old,_,secs=variants["low"]
        if old["status"]=="overflow":
            t=perf_counter();z=compute(hi);variants["restart_wide"]=(z,z["calls"]+old["calls"],perf_counter()-t+secs)
        else:variants["restart_wide"]=variants["low"]
        gold=reference(q);wide_ref=compare(variants["wide"][0])
        for k,(z,calls,t) in variants.items():
            status=z["status"];refs=compare(z)
            u=groups.setdefault(f,{}).setdefault(k,Counter())
            u["n"]+=1;u["dispatches"]+=calls;u["exact"]+=int(refs==gold)
            u["seconds"]+=t;u["no_partial_solution_failures"]+=int(refs is None and z["rank"] is None)
            u["agrees_with_fixed_wide"]+=int(refs is not None and refs==wide_ref)
            notes.append(dict(i=i,group=f,mode=k,status=status,first_failure=z["failure"],
                promotions=z["promotions"],dispatches=calls,exact=refs==gold,no_final=z["final"] is None))
    atom(a.out,dict(seed=a.seed,seal=h,result=groups,notes=notes,
        weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),cpu_seconds=process_time()-c))
    print(json.dumps({k:{m:[t["exact"],t["n"],t["dispatches"]] for m,t in z.items()} for k,z in groups.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83),required=True);p.add_argument("--threads",type=int,default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    for k in ("out","weights"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();d=examples();run(a,d,hash_doc(d))
