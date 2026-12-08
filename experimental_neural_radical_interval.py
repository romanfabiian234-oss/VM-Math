"""Optional exact root filtering by rational interval; no value approximations."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from discrete_fraction_runtime import presence,compare_lanes
from discrete_rational_runtime import product_bits
from experimental_neural_mobius import solve,_readable
from expression_eval import Unsupported
from learned_radical_field import RadicalField
from learned_radical_order import compare,compare_rational_bound
from vm_inverse_policy import load_policy
from vm_math_affine_neural_expression import parser_for
from vm_root_digit_policy import compile_policy,load_policy as load_digits


_BOUND=re.compile(r"-?(?:0|[1-9][0-9]{0,9})(?:/[1-9][0-9]{0,9})?\Z")


def pack_bound(token,width):
    """Parse only an explicit small rational literal, never an equation."""
    if token is None:return None
    if type(token) is not str or _BOUND.fullmatch(token) is None:
        raise Unsupported("invalid_interval_literal")
    signed=token.startswith("-")
    a,_,b=token.lstrip("-").partition("/")
    n,d=int(a),int(b or "1")
    if max(n.bit_length(),d.bit_length())>width:raise Unsupported("interval_literal_overflow")
    return int(signed and n!=0),*(np.array([int(k) for k in f"{v:0{width}b}"],np.uint8) for v in (n,d))


def rational_compare(u,v,backend):
    table,_,adder,enable=backend
    for z in (u,v):
        if not presence(z[2][None],table)[0]:raise Unsupported("zero_interval_denominator")
    if u[0]!=v[0]:
        return -1 if u[0] else 1,0
    lhs,o=product_bits(u[1][None],v[2][None],adder,enable)
    rhs,p=product_bits(v[1][None],u[2][None],adder,enable)
    if o.any() or p.any():raise Unsupported("interval_comparison_product_error")
    rel=int(compare_lanes(lhs,rhs,table)[0])-1
    return -rel if u[0] else rel,2


def solve_interval(equation,syntax,model,backend,routes,*,lower=None,upper=None,
                   lower_closed=False,upper_closed=False,width=24,root_choose=None,order_mode="fallback"):
    """Set intersection without accepting a partially unverified root list."""
    if type(width) is not int or width not in (24,30) or any(type(v) is not bool for v in (lower_closed,upper_closed)):
        raise ValueError("invalid interval options")
    out=dict(status="refused",reason=None,answers=[],verified=False,global_roots=None,excluded=0,
             algebra_alu=0,order_alu=0,comparison_products=0,checks=[])
    try:
        lo,hi=(pack_bound(x,width) for x in (lower,upper))
        if lo is not None and hi is not None:
            s,c=rational_compare(lo,hi,backend);out["comparison_products"]+=c
            if s>0:raise Unsupported("reversed_interval")
            empty=s==0 and not (lower_closed and upper_closed)
        else:empty=False
        z=solve(equation,syntax,model,backend,routes,width=width,identity_fast=True,radical=True,
                radical_fast=True,radical_conjugate=True,primitive_cross=True,root_choose=root_choose)
        out["algebra_alu"]=z["arithmetic_calls"]
        if z["status"]=="refused":
            raise Unsupported(z["reason"])
        if z["status"]=="none":
            out.update(status="none",global_roots=0,verified=True)
            return out
        ds=z["radical_solutions"]
        rs=z["solutions"]
        if not z["forward_verified"] or not (ds or rs):
            raise Unsupported("unverified_equation_root_set")
        out["global_roots"]=len(ds or rs)
        if empty:
            out.update(status="none",excluded=len(ds or rs),verified=True)
            return out
        field=RadicalField(z["discriminant"],backend,routes,fast=True) if ds else None
        answers=[]
        for i,r in enumerate(ds or rs):
            admit=True
            for side,bound,closed in (("lower",lo,lower_closed),("upper",hi,upper_closed)):
                if bound is None:continue
                if ds:
                    q=(compare_rational_bound(field,r,bound) if order_mode=="wide_bound"
                       else compare(field,r,field.embed(bound),mode=order_mode))
                    out["order_alu"]+=q["calls"];out["comparison_products"]+=q["comparison_products"]
                    if q["status"]!="ok":raise Unsupported(q["reason"])
                    s=q["sign"]
                else:
                    s,c=rational_compare(r,bound,backend);out["comparison_products"]+=c
                yes=(s>=0 if closed else s>0) if side=="lower" else (s<=0 if closed else s<0)
                out["checks"].append(dict(root_index=i,side=side,sign=s,closed=closed,within=yes))
                admit&=yes
            if admit:
                if ds:
                    answers.append(dict(p=_readable(r[0]),q=_readable(r[1]),d=_readable(z["discriminant"])))
                else:answers.append(_readable(r))
        out.update(status=("none","unique","two")[len(answers)],answers=answers,verified=True,
                   excluded=out["global_roots"]-len(answers))
    except Unsupported as e:
        out["reason"]=str(e)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("equation")
    p.add_argument("--policy",type=Path,required=True);p.add_argument("--root-policy",type=Path,required=True)
    p.add_argument("--stack",type=Path,default=Path(__file__).resolve().parent/"checkpoints")
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--order-mode",choices=("squares","ratio","fallback","wide","fallback_wide","wide_bound"),default="fallback")
    p.add_argument("--width",type=int,choices=(24,30),default=24)
    for k in ("lower","upper"):
        p.add_argument("--"+k)
        p.add_argument("--"+k+"-closed",action="store_true")
    a=p.parse_args()
    import torch
    from audit_adaptive_rational_input import load_stack
    torch.set_num_threads(1)
    _,b,ar,*_=load_stack(a.stack,a.seed);m,_=load_policy(a.policy);dr,_=load_digits(a.root_policy)
    q=compile_policy(dr)
    z=solve_interval(a.equation,parser_for(7 if a.seed==37 else 23),m,b,ar,
        lower=a.lower,upper=a.upper,lower_closed=a.lower_closed,upper_closed=a.upper_closed,
        width=a.width,root_choose=lambda r:q[r],order_mode=a.order_mode)
    print(json.dumps(z,allow_nan=False))
