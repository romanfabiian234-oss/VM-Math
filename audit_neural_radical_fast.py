"""Interleaved end-to-end measurement, including packed coefficient parity."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from audit_adaptive_rational_input import load_stack
from experimental_neural_mobius import solve,_readable
from train_value_support_verifier import atom
from vm_inverse_policy import load_policy
from vm_math_affine_neural_expression import parser_for
from vm_neural_radical_oracle import verify_radical
from vm_root_digit_policy import compile_policy,load_policy as load_digits


def same(a,b):
    if type(a)!=type(b):return False
    if isinstance(a,np.ndarray):return a.dtype==b.dtype and np.array_equal(a,b)
    if isinstance(a,(tuple,list)):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b,strict=True))
    return a==b


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    _,b,ar,*_=load_stack(a.stack,a.seed)
    net,cfg=load_policy(a.inverse);root,cfg2=load_digits(a.digits)
    if (cfg["seed"],cfg["arm"],cfg2["seed"])!=(a.seed,"local",a.seed):raise ValueError("wrong checkpoint")
    q=compile_policy(root);p=parser_for(7 if a.seed==37 else 23);src=a.fixture.read_bytes()
    rows=json.loads(src);t0=process_time();counts=defaultdict(Counter);details=[]
    comparable=("status","reason","cross","radical_solutions","solutions","discriminant",
                "forward_verified","excluded_domains","projective","paths","predicted_routes","forward")
    for j,row in enumerate(rows):
        sq={};d={}
        for name in (("fast","strict") if j%2 else ("strict","fast")):
            t=perf_counter()
            z=solve(row["equation"],p,net,b,ar,width=a.width,identity_fast=True,quadratic=True,
                    root_choose=lambda r:q[r],radical=True,radical_fast=a.conjugation or name=="fast",
                    radical_conjugate=a.conjugation and name=="fast")
            now=perf_counter()-t
            ver=None
            if z["radical_solutions"]:
                form=[dict(p=_readable(u),q=_readable(v),d=_readable(z["discriminant"])) for u,v in z["radical_solutions"]]
                ver=verify_radical(row["equation"],form)["ok"] and z["forward_verified"]
            if a.conjugation and name=="fast" and z["radical_solutions"]:
                p0=z.get("radical_proof",{})
                if p0.get("explicit_roots")!=1 or p0.get("implied_roots")!=1:
                    raise ValueError("missing one-explicit one-implied proof")
            sq[name]=z
            d[name]=dict(n=1,status=z["status"],reason=z["reason"],wall=now,alu=z["arithmetic_calls"],
                         field_alu=z["radical_arithmetic_calls"],verified=ver,
                         explicit_root_checks=z.get("radical_proof",{}).get("explicit_roots",len(z["radical_solutions"])))
            counts[name].update({k:v for k,v in d[name].items() if k not in ("status","reason","verified")})
        match=all(same(sq["strict"][k],sq["fast"][k]) for k in comparable)
        counts["parity"].update(n=int(match))
        details.append(dict(id=row["id"],family=row["family"],match=match,modes=d))
        print(json.dumps([row["id"],match,d["strict"]["alu"],d["fast"]["alu"]]),flush=True)
    res=dict(seed=a.seed,results=counts,details=details,fixture_sha=sha256(src).hexdigest(),cpu_seconds=process_time()-t0)
    atom(a.out,res);print(json.dumps(counts))
    if counts["parity"]["n"]!=len(rows) or any(x["modes"]["fast"]["verified"] is False for x in details):
        raise ValueError("failed predeclared optimized parity; evidence retained")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--threads",type=int,default=1)
    p.add_argument("--seed",type=int,choices=(37,83),default=37);p.add_argument("--width",type=int,choices=(24,30),default=24)
    p.add_argument("--conjugation",action="store_true")
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    for x in ("fixture","inverse","digits","out"):p.add_argument("--"+x,type=Path,required=True)
    audit(p.parse_args())
