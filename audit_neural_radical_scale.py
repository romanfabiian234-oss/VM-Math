"""Prespecified cross-polynomial scaling stress; exact comparisons are offline."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction
import json
from pathlib import Path
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from experimental_neural_mobius import solve,_readable
from train_value_support_verifier import atom
from vm_inverse_policy import load_policy
from vm_math_affine_neural_expression import parser_for
from vm_neural_quadratic_oracle import classify_quadratic
from vm_neural_radical_oracle import classify_radical,verify_radical
from vm_root_digit_policy import compile_policy,load_policy as load_digits


def literal(n):
    if n<0:return "(0-"+literal(-n)+")"
    q,r=divmod(n,30)
    return str(n) if n<=30 else f"({literal(q)}*30+{r})"


def panel():
    # Scale-free exact roots don't change. The scale is sealed here before testing.
    for i,(s,c,k) in enumerate(((2,1,1),(11,3,2),(20,2,3),(37,5,4),(1700,1,1),(1900,2,2),
                 (2500,5,7),(4100,3,2),(5300,5,4),(6700,4,9),(8500,7,13),(9900,10,3),
                 (2500,1,-2),(6700,4,-5),(9900,4,-4),(12400,0,-5)),1):
        p=literal(s);cc=literal(c);kk=literal(k)
        yield f"scale-{i:02}",f"{p}*x=({p}*{kk})/(x+{cc})","square_factor"
    for i,e in enumerate(("x=31/(x+2)","x=7/(x+3)","(x/7)=2/(x+4)","(x/7)=(5/3)/(x+4)"),1):
        # First row deliberately out of the literal grammar; others need not rescale.
        yield f"scale-control-{i:02}",e,"control"


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    _,b,ar,*_=load_stack(a.stack,a.seed)
    net,cfg=load_policy(a.inverse);d,m=load_digits(a.digits)
    if (cfg["seed"],m["seed"])!=(a.seed,a.seed):raise ValueError("different seed")
    table=compile_policy(d);p=parser_for(7 if a.seed==37 else 23);start=process_time();r=defaultdict(Counter);details=[]
    for j,(i,eq,family) in enumerate(panel()):
        qa=classify_quadratic(eq);ra=classify_radical(eq);records={}
        expected="two_irrational" if ra["status"]=="two" else qa["status"]
        for flag in ((False,True) if j%2==0 else (True,False)):
            t=perf_counter()
            z=solve(eq,p,net,b,ar,width=24,identity_fast=True,radical=True,radical_fast=True,
                    root_choose=lambda r:table[r],primitive_cross=flag)
            dt=perf_counter()-t;key="primitive" if flag else "strict"
            if z["radical_solutions"]:
                values=[dict(p=_readable(x),q=_readable(y),d=_readable(z["discriminant"]))
                        for x,y in z["radical_solutions"]]
                exact=verify_radical(eq,values)["ok"]
            else:
                values=[_readable(x) for x in z.get("solutions",[])]
                exact={Fraction(v) for v in values}=={Fraction(v) for v in qa["answers"]} and qa["status"]==expected
            exact=bool(exact and expected==z["status"] and (not values or z["forward_verified"]))
            note=z.get("primitive_cross",{})
            v=dict(status=z["status"],reason=z["reason"],values=values,exact=exact,alu=z["arithmetic_calls"],
                   gcd_calls=note.get("gcd_calls",0),factor=_readable(note.get("factor")),wall=dt)
            r[key].update(n=1,exact=int(exact),false_roots=int(bool(values) and not exact),wall=dt,alu=v["alu"],gcd=v["gcd_calls"])
            records[key]=v
        r["paired"].update(gained=int(records["primitive"]["exact"] and not records["strict"]["exact"]),
                           lost=int(records["strict"]["exact"] and not records["primitive"]["exact"]))
        details.append(dict(id=i,family=family,equation=eq,expected=expected,modes=records))
        print(json.dumps([i,records["strict"]["status"],records["primitive"]["status"],records["primitive"]["reason"]]),flush=True)
    out=dict(seed=a.seed,results=r,details=details,cpu_seconds=process_time()-start)
    atom(a.out,out);print(json.dumps(r))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--threads",type=int,default=1)
    p.add_argument("--seed",type=int,choices=(37,83),default=37);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    for k in ("inverse","digits","out"):p.add_argument("--"+k,type=Path,required=True)
    audit(p.parse_args())
