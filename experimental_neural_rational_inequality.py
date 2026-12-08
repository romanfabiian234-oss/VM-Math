"""Opt-in exact sign charts for bounded learned one-variable rational expressions."""
import argparse
from functools import cmp_to_key
import json
from pathlib import Path
import re

import numpy as np

from discrete_fraction_runtime import presence
from experimental_neural_mobius import solve, _readable, _json_default
from experimental_neural_radical_interval import pack_bound, rational_compare
from expression_eval import Unsupported
from four_op_register_runtime import execute
from learned_gauss_three import ERR
from learned_radical_field import RadicalField
from learned_radical_order import compare, compare_rational_bound


REL = re.compile(r"(<=|>=|<|>)")


def components(intervals,points):
    """Merge selected adjacent cells only across an admitted boundary point."""
    cells=[]
    for j,row in enumerate(intervals):
        cells.append((row["selected"],row["lower"],row["upper"],False,False))
        if j<len(points):
            p=points[j]
            cells.append((p["selected"],p["point"],p["point"],True,True))
    out=[];i=0
    while i<len(cells):
        if not cells[i][0]:
            i+=1
            continue
        j=i
        while j+1<len(cells) and cells[j+1][0]:
            j+=1
        _,lo,_,lc,_=cells[i]
        _,_,hi,_,uc=cells[j]
        out.append(dict(lower=lo,upper=hi,lower_closed=lc,upper_closed=uc))
        i=j+1
    return out


def solve_inequality(inequality,syntax,model,backend,routes,*,width=24,root_choose=None,primitive_cross=False):
    """Return verified open intervals and separate point cells (no merging)."""
    if type(width) is not int or width not in (24,30) or type(primitive_cross) is not bool:
        raise ValueError("expected width 24 or 30")
    proof=dict(algebra_alu=0,radical_alu=0,pole_alu=0,order_alu=0,
               comparison_products=0,comparisons=0,original_poles=0,net_poles=0,formal_roots=0)
    out=dict(status="refused",reason=None,relation=None,intervals=[],points=[],excluded_cuts=[],components=[],
             sign_at_positive_infinity=None,discriminant=None,proof=proof)
    table=backend[0]
    table.validate()
    zero=pack_bound("0",width)

    def is_zero(reg):
        return not bool(presence(reg[1][None],table)[0])

    def sign(reg):
        return 0 if is_zero(reg) else -1 if reg[0] else 1

    def alu(op,a,b):
        s=np.asarray([[a[0],b[0]]],dtype=np.uint8)
        n,d=(np.stack((a[j],b[j]))[None] for j in (1,2))
        plan=np.asarray([[[op,0,1]]],dtype=np.int16)
        proof["pole_alu"]+=1
        sig,num,den,code,_,_=execute(s,n,d,plan,backend,routes)
        if code[0]!=1:
            raise Unsupported(ERR[int(code[0])])
        return int(sig[0]),num[0].copy(),den[0].copy()

    try:
        if not isinstance(inequality,str) or not inequality.isascii() or len(inequality)>660:
            raise Unsupported("inequality_bound")
        p=REL.split(inequality)
        if len(p)!=3 or not p[0].strip() or not p[2].strip() or "=" in p[0]+p[2]:
            raise Unsupported("one_inequality_required")
        lhs,rel,rhs=p
        out["relation"]=rel
        solved=solve(lhs+"="+rhs,syntax,model,backend,routes,width=width,root_choose=root_choose,
                     sign_chart=True,radical=True,identity_fast=True,radical_fast=True,primitive_cross=primitive_cross)
        proof["algebra_alu"]=solved["arithmetic_calls"]
        proof["radical_alu"]=solved.get("radical_arithmetic_calls",0)
        if primitive_cross:proof["gcd_calls"]=solved.get("primitive_cross",{}).get("gcd_calls",0)
        chart=solved.get("chart",{})
        if not chart.get("complete"):
            raise Unsupported(solved.get("reason") or "incomplete_sign_chart")
        if solved["status"]=="refused" and solved.get("reason")!="indeterminate_identity":
            raise Unsupported(solved.get("reason") or "uncertified_cross_roots")
        cross=solved["cross"]
        sides=solved["projective"]
        out["discriminant"]=solved.get("discriminant")
        if not cross or any(z is None for z in cross) or len(sides)!=2:
            raise Unsupported("missing_sign_certificate")

        lead=next((sign(z) for z in cross if not is_zero(z)),0)
        num_degree=next((2-i for i,z in enumerate(cross) if not is_zero(z)),-1)
        formal=chart["formal_roots"]
        if ((num_degree<1 and formal) or (num_degree==1 and len(formal)!=1)
                or len(formal)>2 or (chart["double"] and (num_degree!=2 or len(formal)!=1))
                or (num_degree==2 and len(formal)==1 and not chart["double"])
                or (chart["radical"] and len(formal)!=2)):
            raise Unsupported("invalid_cross_root_inventory")
        proof["original_poles"]=len(chart["original_poles"])
        proof["formal_roots"]=len(formal)
        events=[]

        def add(kind,value,source,multiplicity=1):
            point=dict(kind=kind,value=value)
            if kind=="radical":
                point["d"]=out["discriminant"]
            events.append((point,source,multiplicity))

        for pole in chart["original_poles"]:
            add("rational",pole,"hole")
        for _,_,c,d in sides:
            if is_zero(c):
                if is_zero(d):
                    raise Unsupported("identically_zero_denominator")
                lead*=sign(d)
            else:
                lead*=sign(c)
                pole=alu(3,alu(1,zero,d),c)
                add("rational",pole,"denominator")
                proof["net_poles"]+=1
        for root in formal:
            add("radical" if chart["radical"] else "rational",root,"numerator",
                2 if chart["double"] else 1)
        out["sign_at_positive_infinity"]=lead
        field=None
        if chart["radical"]:
            if out["discriminant"] is None:
                raise Unsupported("missing_radical_radicand")
            field=RadicalField(out["discriminant"],backend,routes,fast=True)
            proof["order_alu"]+=field.calls

        def order(a,b):
            proof["comparisons"]+=1
            x,y=a["value"],b["value"]
            rk,sk=a["kind"],b["kind"]
            if rk==sk=="rational":
                cmp,work=rational_compare(x,y,backend)
                proof["comparison_products"]+=work
                return cmp
            reverse=rk=="rational"
            if reverse:
                x,y=y,x
            if rk==sk=="radical":
                # The two conjugate roots normally share the rational part;
                # comparing their radical coefficients is sufficient then.
                if field._same(x[0],y[0]):
                    cmp,work=rational_compare(x[1],y[1],backend)
                    proof["comparison_products"]+=work
                    return cmp
                result=compare(field,x,y,mode="fallback_wide")
            else:
                result=compare_rational_bound(field,x,y)
            proof["order_alu"]+=result["calls"]
            proof["comparison_products"]+=result["comparison_products"]
            if result["status"]!="ok":
                raise Unsupported(result["reason"])
            return -result["sign"] if reverse else result["sign"]

        cuts=[]
        for point,source,count in sorted(events,key=cmp_to_key(lambda a,b:order(a[0],b[0]))):
            if not cuts or order(point,cuts[-1]["point"]):
                cuts.append(dict(point=point,hole=0,denominator=0,numerator=0))
            cuts[-1][source]+=count
        if any(c["denominator"] and not c["hole"] for c in cuts):
            raise Unsupported("net_pole_missing_from_original_domain")

        def selected(s):
            return s<0 if rel=="<" else s<=0 if rel=="<=" else s>0 if rel==">" else s>=0

        intervals=[]
        points=[]
        excluded=[]
        right=None
        s=lead
        for cut in reversed(cuts):
            x=cut["point"]
            intervals.append(dict(lower=x,upper=right,sign=s,selected=selected(s)))
            hole=bool(cut["hole"] or cut["denominator"])
            value=None if hole else 0
            points.append(dict(point=x,sign=value,selected=False if hole else selected(value),
                               excluded=hole,original_poles=cut["hole"],
                               denominator_multiplicity=cut["denominator"],
                               numerator_multiplicity=cut["numerator"]))
            if hole:
                excluded.append(x)
            if (cut["numerator"]+cut["denominator"])%2:
                s=-s
            right=x
        intervals.append(dict(lower=None,upper=right,sign=s,selected=selected(s)))
        intervals,points=intervals[::-1],points[::-1]
        out.update(status="ok",intervals=intervals,points=points,excluded_cuts=excluded[::-1],
                   components=components(intervals,points))
    except Unsupported as exc:
        out["reason"]=str(exc)
    return out


def _endpoint(z):
    if z is None:
        return None
    if z["kind"]=="rational":
        return _readable(z["value"])
    u,v=z["value"]
    return dict(p=_readable(u),q=_readable(v),d=_readable(z["d"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inequality")
    p.add_argument("--policy",type=Path,required=True)
    p.add_argument("--root-policy",type=Path)
    p.add_argument("--stack",type=Path,default=Path(__file__).resolve().parent/"checkpoints")
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--primitive-cross",action="store_true")
    p.add_argument("--width",type=int,choices=(24,30),default=24)
    a=p.parse_args()
    import torch
    from audit_adaptive_rational_input import load_stack
    from vm_inverse_policy import load_policy
    from vm_math_affine_neural_expression import parser_for
    from vm_root_digit_policy import compile_policy,load_policy as load_digits
    torch.set_num_threads(1)
    _,backend,routes,*_=load_stack(a.stack,a.seed)
    model,_=load_policy(a.policy)
    choose=None
    if a.root_policy is not None:
        digit,_=load_digits(a.root_policy)
        decision=compile_policy(digit)
        choose=lambda relation:decision[relation]
    z=solve_inequality(a.inequality,parser_for(7 if a.seed==37 else 23),model,backend,routes,
                       width=a.width,root_choose=choose,primitive_cross=a.primitive_cross)
    for cell in [*z["intervals"],*z["components"]]:
        for k in ("lower","upper"):
            cell[k]=_endpoint(cell[k])
    for cell in z["points"]:
        cell["point"]=_endpoint(cell["point"])
    z["excluded_cuts"]=[_endpoint(x) for x in z["excluded_cuts"]]
    z["discriminant"]=_readable(z["discriminant"])
    print(json.dumps(z,default=_json_default,allow_nan=False))


if __name__=="__main__":
    main()
