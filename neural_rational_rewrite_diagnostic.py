"""Offline exact certificate verification for bounded affine-denominator equations.

This module does not plan runtime proofs. It checks supplied clearing actions
and measures whether a learned ordering would have headroom on generated data.
Coefficient order is constant, x, x².
"""
from fractions import Fraction as Q
from math import isqrt
import re

WIDTH=24
POLE=re.compile(r"-?(?:0|[1-9]\d{0,8})(?:/[1-9]\d{0,8})?\Z",re.ASCII)


def _checked(poly):
    if len(poly)>4 or any(max(v.numerator.bit_length(),v.denominator.bit_length())>WIDTH for v in poly):
        raise ValueError("rewrite_arithmetic_bound")
    while len(poly)>1 and not poly[-1]:poly=poly[:-1]
    return tuple(poly)


def _terms(row):
    if not isinstance(row,dict) or not {"left","right"}<=row.keys():
        raise ValueError("invalid_rational_row")
    items=[]
    for sign,k in ((1,"left"),(-1,"right")):
        values=row[k]
        if not isinstance(values,(list,tuple)) or not 1<=len(values)<=12:
            raise ValueError("invalid_rational_side")
        for v in values:
            if (not isinstance(v,(list,tuple)) or len(v)!=4 or
                any(type(i) is not int or abs(i)>=1<<15 for i in v)):
                raise ValueError("invalid_affine_term")
            a,b,c,d=v
            if not c and not d:raise ValueError("zero_denominator")
            pole=Q(-d,c) if c else None
            items.append((_checked((Q(sign*b,c or d),Q(sign*a,c or d))),pole))
    if len({p for _,p in items if p is not None})>2:raise ValueError("too_many_distinct_poles")
    return items


def normalize_row(row):
    return tuple(sorted({p for _,p in _terms(row) if p is not None}))


def _mul(poly,pole):
    out=[Q(0)]*(len(poly)+1)
    for i,v in enumerate(poly):
        term=_checked((-pole*v,))[0]
        out[i]=_checked((out[i]+term,))[0]
        out[i+1]=_checked((out[i+1]+v,))[0]
    return _checked(out)


def _result(poly,excluded):
    if not any(poly):return "identity",[],None
    if len(poly)==1:return "none",[],None
    if len(poly)==2:
        roots={-poly[0]/poly[1]}
    elif len(poly)==3:
        c,b,a=poly
        dis=b*b-4*a*c
        if dis<0:return "none",[],None
        u,v=isqrt(dis.numerator),isqrt(dis.denominator)
        if u*u!=dis.numerator or v*v!=dis.denominator:
            p=-b/(2*a);q=abs(1/(2*a))
            return "two_irrational",[],{"center":str(p),"coefficient":str(q),"radicand":str(dis)}
        sqrt=Q(u,v);roots={(-b-sqrt)/(2*a),(-b+sqrt)/(2*a)}
    else:raise ValueError("unverified_polynomial_degree")
    roots=sorted(roots-set(excluded))
    return ("unique" if len(roots)==1 else "multiple" if roots else "none"),roots,None


def _eval(row,z):
    total=Q(0)
    for sign,k in ((1,"left"),(-1,"right")):
        for a,b,c,d in row[k]:
            total+=sign*(a*z+b)/(c*z+d)
    return total


def verify(row,steps):
    """Check exact solution-set equivalence; no partial proof on refusal."""
    out=dict(status="refused",roots=[],excluded=[],reason=None,checks=0)
    try:
        terms=_terms(row)
        poles=tuple(sorted({p for _,p in terms if p is not None}))
        out["excluded"]=[str(z) for z in poles]
        remaining=set(poles)
        if not isinstance(steps,list) or not 1<=len(steps)<=3:
            raise ValueError("invalid_step_inventory")
        certified=False
        for i,action in enumerate(steps):
            out["checks"]+=1
            if not isinstance(action,dict):raise ValueError("invalid_step")
            if action=={"op":"finish"}:
                if remaining or i+1!=len(steps):raise ValueError("incomplete_or_early_finish")
                certified=True
                break
            if (set(action)!={"op","pole"} or action["op"]!="clear" or
                type(action["pole"]) is not str or not POLE.fullmatch(action["pole"])):
                raise ValueError("invalid_clear")
            p=Q(action["pole"])
            if p not in remaining or action["pole"]!=str(p):raise ValueError("uncertified_multiplier")
            # On the original domain x−p is nonzero; cancel exactly one
            # normalized matching factor or multiply that term polynomial.
            terms=[(poly,None) if q==p else (_mul(poly,p),q) for poly,q in terms]
            remaining.remove(p)
        if not certified or any(q is not None for _,q in terms):raise ValueError("incomplete_proof")
        poly=(Q(0),)
        for p,_ in terms:
            poly=_checked(tuple((poly[j] if j<len(poly) else 0)+(p[j] if j<len(p) else 0)
                                for j in range(max(len(poly),len(p)))))
        kind,roots,radical=_result(poly,poles)
        if any(_eval(row,z)!=0 for z in roots):raise ValueError("original_substitution_failed")
        out.update(status=kind,roots=[str(z) for z in roots],polynomial=[str(x) for x in poly],radical=radical)
    except (ValueError,ZeroDivisionError) as e:
        out.update(reason=str(e))
    return out
