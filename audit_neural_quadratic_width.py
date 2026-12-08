"""Predeclared exact discriminant boundaries, with unchanged trained weights."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_neural_rational_quadratic import normalized
from experimental_neural_inverse import format_value
from experimental_neural_mobius import solve
from train_value_support_verifier import atom
from vm_inverse_policy import load_policy
from vm_math_affine_neural_expression import parser_for
from vm_neural_quadratic_oracle import classify_quadratic
from vm_root_digit_policy import compile_policy,load_policy as load_digits


def literal(x):
    if not 0<=x<=100000:raise ValueError("fixture numeral")
    if x<=30:return str(x)
    q,r=divmod(x,30)
    return f"({literal(q)}*30+{r})"


def panel():
    for d in (300,1005,1500,2047,2300,4097,6000,9000,12000,15000,16000,16383,16384):
        r=literal(d); eq=f"(x-17)=({r}*{r})/(x-17)"
        yield eq,[Fraction(17-d),Fraction(17+d)],(4*d*d).bit_length(),False
    for d in (4097,16383,16384):
        r=literal(d);eq=f"(x-17)=(0-{r}*{r})/(x-17)"
        yield eq,[],(4*d*d).bit_length(),True


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    _,b,ar,*_=load_stack(a.stack,a.seed)
    inv,im=load_policy(a.inverse);dm,dmeta=load_digits(a.digits);q=compile_policy(dm)
    if (im["seed"],im["arm"],dmeta["seed"])!=(a.seed,"local",a.seed):raise ValueError("weights differ")
    par=parser_for(7 if a.seed==37 else 23);t=process_time()
    counts=defaultdict(Counter);details=[]
    for j,(eq,ans,discbits,negative) in enumerate(panel()):
        key=classify_quadratic(eq)
        if key["status"]!=("none" if negative else "two") or normalized(key["answers"])!=normalized(ans):
            raise ValueError("offline fixture mismatch")
        row={}
        for width in ((24,30) if j%2==0 else (30,24)):
            tic=perf_counter()
            z=solve(eq,par,inv,b,ar,width=width,identity_fast=True,quadratic=True,root_choose=lambda rel:q[rel].astype(bool))
            sec=perf_counter()-tic
            actual="refused" if discbits>width else key["status"]
            got=normalized(format_value(x) for x in z["solutions"])
            exact=z["status"]==actual and got==(normalized(ans) if actual!="refused" else [])
            if got and z["forward_verified"] is not True:raise ValueError("unverified root")
            counts[str(width)].update(n=1,expected_complete=int(actual!="refused"),expected_refusal=int(actual=="refused"),
                exact=int(exact),actual_complete=int(z["status"] in ("none","two")),wall_seconds=sec)
            row[str(width)]=dict(exact=exact,expected=actual,status=z["status"],reason=z["reason"],answers=got)
        details.append(dict(id=f"quadratic-precision-{j+1:02}",discriminant_bits=discbits,negative=negative,equation=eq,modes=row))
        print(json.dumps([discbits,negative,row["24"]["status"],row["30"]["status"]]),flush=True)
    result=dict(seed=a.seed,results=counts,details=details,cpu_seconds=process_time()-t)
    atom(a.out,result);print(json.dumps(counts))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--threads",type=int,default=1)
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    for k in ("inverse","digits","out"):p.add_argument("--"+k,type=Path,required=True)
    audit(p.parse_args())
