"""Independent exact audit of optional learned-rational quadratic completion."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import torch

from audit_adaptive_rational_input import load_stack
from experimental_neural_inverse import format_value
from experimental_neural_mobius import solve
from train_value_support_verifier import atom
from vm_inverse_policy import load_policy
from vm_math_affine_neural_expression import parser_for
from vm_neural_quadratic_oracle import classify_quadratic
from vm_root_digit_policy import compile_policy, load_policy as load_digits


def normalized(vals):
    return [str(x) for x in sorted(set(Fraction(v) for v in vals))]


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    _,b,ar,*_=load_stack(a.stack,a.seed)
    net,m=load_policy(a.inverse);digit,d=load_digits(a.digits)
    if (m["seed"],m["arm"],d["seed"])!=(a.seed,"local",a.seed):raise ValueError("different frozen policies")
    rules=compile_policy(digit)
    par=parser_for(7 if a.seed==37 else 23)
    source=a.fixture.read_bytes();panel=json.loads(source)
    t=process_time();ts=defaultdict(Counter);dets=[];parity=0
    for j,row in enumerate(panel):
        e=row["equation"];gold=classify_quadratic(e);ans=normalized(row.get("answers",row.get("answer",[])))
        if (gold["status"],normalized(gold["answers"]))!=(row["status"],ans):
            raise ValueError(f"label disagreement {row['id']}: {gold}")
        modes=("linear_only","sqrt_control","learned");modes=modes[j%3:]+modes[:j%3]
        z={}
        for mode in modes:
            before=perf_counter()
            result=solve(e,par,net,b,ar,width=24,identity_fast=True,quadratic=mode!="linear_only",
                         root_choose=(lambda rel:rules[rel].astype(bool)) if mode=="learned" else None)
            elapsed=perf_counter()-before
            regs=result.get("solutions",[])
            if result["status"]=="unique" and not regs and result.get("value") is not None:
                regs=[result["value"]]
            got=normalized(format_value(v) for v in regs)
            # Status and solution set, not just a numeric coincidence.
            correct=result["status"]==gold["status"] and got==ans
            bad_accept=bool(got and not correct)
            if len(got)!=len(regs):raise ValueError("duplicate solutions advertised")
            total=dict(n=1,exact_status_and_roots=int(correct),wrong_roots=int(bad_accept),
                       positive=int(bool(ans)),correct_roots=int(bool(ans) and correct),
                       correct_none=int(not ans and correct and gold["status"]=="none"),
                       correct_refusal=int(not ans and correct and gold["status"]=="refused"),
                       arithmetic_calls=result["arithmetic_calls"],wall_seconds=elapsed)
            if (got and result.get("forward_verified") is not True) or (result["status"] in ("refused","none") and regs):
                raise ValueError(f"unverified or leaking outputs {row['id']}")
            ts[mode].update(total)
            z[mode]=dict(**total,status=result["status"],reason=result["reason"],answers=got)
        parity+=int(all(z["learned"][k]==z["sqrt_control"][k] for k in ("status","reason","answers")))
        dets.append(dict(id=row["id"],family=row["family"],expected=gold,policies=z))
        print(json.dumps([row["id"],gold["status"],z["learned"]["status"],z["learned"]["answers"]]),flush=True)
    r=dict(seed=a.seed,fixture=sha256(source).hexdigest(),digit_sha=sha256(a.digits.read_bytes()).hexdigest(),
           inverse_sha=sha256(a.inverse.read_bytes()).hexdigest(),results=ts,parity=parity,details=dets,
           cpu_seconds=process_time()-t)
    atom(a.out,r);print(json.dumps(dict(results=ts,parity=parity)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,default=1);p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    for k in ("fixture","digits","inverse","out"):p.add_argument("--"+k,type=Path,required=True)
    audit(p.parse_args())
