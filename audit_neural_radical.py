"""Paired end-to-end radical coverage and exact verification at frozen weights."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import torch

from audit_adaptive_rational_input import load_stack
from experimental_neural_mobius import solve, _readable
from train_value_support_verifier import atom
from vm_inverse_policy import load_policy
from vm_math_affine_neural_expression import parser_for
from vm_neural_quadratic_oracle import classify_quadratic
from vm_neural_radical_oracle import verify_radical
from vm_root_digit_policy import compile_policy, load_policy as root_policy


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    _,b,ar,*_=load_stack(a.stack,a.seed)
    net,m=load_policy(a.inverse);root,k=root_policy(a.digits)
    if (m["seed"],m["arm"],k["seed"])!=(a.seed,"local",a.seed):raise ValueError("wrong frozen policy")
    rule=compile_policy(root);src=a.fixture.read_bytes();rows=json.loads(src)
    p=parser_for(7 if a.seed==37 else 23);n=Counter();details=[];t0=process_time()
    for j,row in enumerate(rows):
        e,row_status=row["equation"],row["status"]
        if row_status=="two_irrational":
            labelled=verify_radical(e,row["answer"])
            if not labelled["ok"]:raise ValueError("incorrect independent radical label "+row["id"])
        else:
            q=classify_quadratic(e)
            if q["status"]!=row_status or {Fraction(x) for x in q["answers"]}!={Fraction(x) for x in row["answer"]}:
                raise ValueError("incorrect independent control label "+row["id"])
        record={}
        for enabled in ((True,False) if j%2==0 else (False,True)):
            t=perf_counter()
            v=solve(e,p,net,b,ar,width=a.width,identity_fast=True,quadratic=True,
                    root_choose=lambda r:rule[r],radical=enabled)
            elapsed=perf_counter()-t
            if v.get("radical_solutions"):
                val=[dict(p=_readable(x),q=_readable(y),d=_readable(v["discriminant"]))
                     for x,y in v["radical_solutions"]]
                exact=verify_radical(e,val)["ok"] and row_status=="two_irrational"
            else:
                val=[_readable(x) for x in v.get("solutions",[])]
                exact=row_status!="two_irrational" and {Fraction(x) for x in val}=={Fraction(x) for x in row["answer"]}
            exact=bool(exact and row_status==v["status"] and (not val or v["forward_verified"]))
            code="radical" if enabled else "prior"
            record[code]=dict(status=v["status"],reason=v["reason"],answers=val,exact=exact,
                 width=a.width,alu=v["arithmetic_calls"],field_alu=v.get("radical_arithmetic_calls",0),
                 wall=elapsed,forward=v["forward_verified"])
            n.update({f"{code}_exact":int(exact),f"{code}_wrong_roots":int(bool(val) and not exact),
                      f"{code}_wall":elapsed,f"{code}_alu":v["arithmetic_calls"]})
        n.update(n=1,radical_targets=int(row_status=="two_irrational"),
                 scope_gains=int(record["radical"]["exact"] and not record["prior"]["exact"]),
                 lost=int(record["prior"]["exact"] and not record["radical"]["exact"]))
        details.append(dict(id=row["id"],family=row["family"],expected=row_status,modes=record))
        print(json.dumps([row["id"],record["radical"]["status"],record["radical"]["reason"]]),flush=True)
    ret=dict(seed=a.seed,width=a.width,fixture_sha=sha256(src).hexdigest(),results=n,details=details,cpu_seconds=process_time()-t0)
    atom(a.out,ret);print(json.dumps(n))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--width",type=int,choices=(24,30),default=24);p.add_argument("--threads",type=int,default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    for x in ("fixture","inverse","digits","out"):p.add_argument("--"+x,type=Path,required=True)
    audit(p.parse_args())
