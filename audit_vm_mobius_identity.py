"""Interleaved identical-proof audit: skip only admitted exact identities."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from audit_adaptive_rational_input import load_stack
from experimental_neural_mobius import solve
from train_value_support_verifier import atom
from vm_inverse_policy import load_policy
from vm_math_affine_neural_expression import parser_for


def equal(x,y):
    if type(x) is not type(y):return False
    if isinstance(x,np.ndarray):return x.dtype==y.dtype and np.array_equal(x,y)
    if isinstance(x,(list,tuple)):
        return len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y,strict=True))
    return x==y


VISIBLE=("status","reason","value","cross","projective","paths","predicted_routes","forward","forward_verified")


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    _,b,ar,*_=load_stack(a.stack,a.seed)
    net,cfg=load_policy(a.policy)
    if (cfg["arm"],cfg["seed"])!=("local",a.seed):raise ValueError("wrong frozen policy")
    par=parser_for(7 if a.seed==37 else 23);start=process_time()
    ms=defaultdict(Counter);pairs=[];source=a.fixture.read_bytes()
    for i,d in enumerate(json.loads(source)):
        obs={};rec={}
        for fast in ((False,True) if i%2==0 else (True,False)):
            t=perf_counter();z=solve(d["equation"],par,net,b,ar,width=24,identity_fast=fast);elapsed=perf_counter()-t
            obs[fast]=z
            v=dict(n=1,wall_seconds=elapsed,arithmetic_calls=z["arithmetic_calls"],skips=z.get("identity_skips",0),
                   forward_calls=sum(x["stage"][0]=="forward" for x in z["trace"]))
            ms["fast" if fast else "strict"].update(v)
            rec["fast" if fast else "strict"]=v
        old,new=obs[False],obs[True]
        e=all(equal(old[k],new[k]) for k in VISIBLE)
        trace_e=len(old["trace"])==len(new["trace"]) and all(
            x["stage"]==y["stage"] and x["op"]==y["op"] and
            (x["status"]==y["status"] or x["status"]=="ok" and y["status"]=="identity")
            and equal(x["value"],y["value"]) for x,y in zip(old["trace"],new["trace"]))
        ms["parity"].update(n=int(e and trace_e))
        pairs.append(dict(id=d["id"],family=d["family"],status=old["status"],exact_parity=e and trace_e,metrics=rec))
        print(json.dumps([d["id"],e and trace_e,rec["strict"]["arithmetic_calls"],rec["fast"]["arithmetic_calls"]]),flush=True)
    result=dict(seed=a.seed,fixture_sha=sha256(source).hexdigest(),results=ms,details=pairs,cpu_seconds=process_time()-start)
    atom(a.out,result);print(json.dumps(ms))
    if not all(d["exact_parity"] for d in pairs):
        raise ValueError("experimental optimization changed issued calculations or proof")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,default=1);p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    for k in ("fixture","policy","out"):p.add_argument("--"+k,type=Path,required=True)
    audit(p.parse_args())
