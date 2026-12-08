"""Independent exact proof of root membership, including open and closed endpoints."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_neural_radical_order import exact as sign_exact
from experimental_neural_radical_interval import solve_interval
from train_value_support_verifier import atom
from vm_inverse_policy import load_policy
from vm_math_affine_neural_expression import parser_for
from vm_neural_quadratic_oracle import classify_quadratic
from vm_neural_radical_oracle import classify_radical,equal_radical
from vm_root_digit_policy import compile_policy,load_policy as load_digits


def parts(x):
    if isinstance(x,dict):return [Fraction(x[k]) for k in ("p","q","d")]
    if isinstance(x,list):return list(map(Fraction,x))
    return Fraction(x),Fraction(0),Fraction(2)


def same_root(x,y):
    a,b,c=parts(x);d,e,f=parts(y)
    if not b or not e:return not b and not e and a==d
    return equal_radical([str(a),str(b),str(c)],[str(d),str(e),str(f)])


def same_set(x,y):
    return len(x)==len(y) and all(sum(same_root(k,j) for j in y)==1 for k in x) and all(
        sum(same_root(k,j) for j in x)==1 for k in y)


def independent(row):
    lo,hi=(None if row[k] is None else Fraction(row[k]) for k in ("lower","upper"))
    if lo is not None and hi is not None and lo>hi:return "refused",[]
    e=row["equation"]
    rk=classify_radical(e);qk=classify_quadratic(e)
    if rk["status"]=="two":ans=rk["answers"]
    elif qk["status"]=="refused":return "refused",[]
    else:ans=qk["answers"]
    def inside(x):
        p,q,d=parts(x)
        if lo is not None:
            s=sign_exact(p-lo,q,d)
            if s<0 or s==0 and not row["lower_closed"]:return False
        if hi is not None:
            s=sign_exact(p-hi,q,d)
            if s>0 or s==0 and not row["upper_closed"]:return False
        return True
    selected=[x for x in ans if inside(x)]
    return ("none","unique","two")[len(selected)],selected


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    _,b,ar,*_=load_stack(a.stack,a.seed);m,cfg=load_policy(a.inverse);q,r=load_digits(a.digits);q=compile_policy(q)
    if (cfg["seed"],cfg["arm"],r["seed"])!=(a.seed,"local",a.seed):raise ValueError("different checkpoint")
    par=parser_for(7 if a.seed==37 else 23);src=a.fixture.read_bytes();rows=json.loads(src)
    if sha256(src).hexdigest()!=a.expect_sha:
        raise ValueError("independent panel seal changed")
    counts=defaultdict(Counter);details=[];t=process_time()
    for j,x in enumerate(rows):
        gold,expected=independent(x)
        if gold!=x["status"] or not same_set(expected,x["answer"]):
            raise ValueError(f"independent label disagrees: {x['id']} ({gold},{expected})")
        data={}
        control=(("fallback","wide","wide_bound") if a.bound_wide else
                 ("fallback","wide") if a.wide else ("squares","fallback"))
        i=j%len(control)
        for mode in control[i:]+control[:i]:
            started=perf_counter()
            z=solve_interval(x["equation"],par,m,b,ar,width=a.width,root_choose=lambda r:q[r],
                             order_mode=mode,**{k:x[k] for k in ("lower","upper","lower_closed","upper_closed")})
            elapsed=perf_counter()-started
            exact=z["status"]==gold and same_set(z["answers"],expected) and (gold=="refused" or z["verified"])
            counts[mode].update(n=1,exact=int(exact),false_roots=int(bool(z["answers"]) and not exact),
                 false_none=int(z["status"]=="none" and gold!="none"),refused=int(z["status"]=="refused"),
                 wall=elapsed,algebra_alu=z["algebra_alu"],order_alu=z["order_alu"],products=z["comparison_products"])
            data[mode]=dict(exact=exact,seconds=elapsed,**z)
        details.append(dict(id=x["id"],family=x["family"],gold=gold,results=data))
        mode="wide_bound" if a.bound_wide else "wide" if a.wide else "fallback"
        print(json.dumps([x["id"],gold,data[mode]["status"],data[mode]["reason"]]),flush=True)
    out=dict(seed=a.seed,width=a.width,results=counts,details=details,fixture_sha=sha256(src).hexdigest(),
             cpu_seconds=process_time()-t)
    atom(a.out,out);print(json.dumps(counts))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--threads",type=int,default=1)
    p.add_argument("--seed",type=int,choices=(37,83),default=37);p.add_argument("--width",type=int,choices=(24,30),default=24)
    p.add_argument("--wide",action="store_true")
    p.add_argument("--bound-wide",action="store_true")
    p.add_argument("--expect-sha",default="863b9865f4555afc2f53b838f9ac2e1c240ea83b8f319ab2ec0e0103ccec0d95")
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    for k in ("fixture","inverse","digits","out"):p.add_argument("--"+k,type=Path,required=True)
    audit(p.parse_args())
