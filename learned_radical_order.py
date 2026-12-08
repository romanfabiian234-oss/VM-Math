"""Opt-in bounded exact ordering of learned quadratic-field registers."""
import numpy as np

from discrete_fraction_runtime import compare_lanes, presence
from discrete_rational_runtime import product_bits
from expression_eval import Unsupported


MODES = ("squares", "ratio", "fallback")


def _valid(field, value):
    if not isinstance(value,(tuple,list)) or len(value)!=2:
        raise ValueError("expected two canonical rational field registers")
    for reg in value:
        field._register(reg)
        if not presence(reg[2][None].astype(np.uint8,copy=False),field.tables)[0]:
            raise Unsupported("zero_denominator")


def _same_sign(x):
    return -1 if x[0] else 1


def _out(start, field, *, sign=None, reason=None, method=None, products=0, attempts=None):
    return dict(status="ok" if reason is None else "refused", sign=sign, reason=reason,
                method=method, calls=field.calls-start, comparison_products=products,
                attempts=[] if attempts is None else attempts)


def sign(field, pair, *, mode="fallback"):
    """Sign of u+v√D for a validated positive nonsquare rational D.

    Compare |u|² to |v|²D, or compare (|u|/|v|)² to D. The learned rational
    ALU enforces stored width; only separate learned comparator products may
    use up to 2w+1 scratch bits. A guard failure is never repaired except
    that fallback mode can try the ratio route after an overflow.
    """
    if mode not in MODES:
        raise ValueError("unknown radical ordering mode")
    start=field.calls
    try:
        _valid(field,pair)
    except Unsupported as err:
        return _out(start,field,reason=str(err),method="input")
    u,v=pair
    uz,vz=(field._zero(z) for z in pair)
    if uz or vz:
        return _out(start,field,sign=0 if uz and vz else _same_sign(v if uz else u),
                    method="zero_coefficient")
    if u[0]==v[0]:
        return _out(start,field,sign=_same_sign(u),method="same_sign")

    a,b=(tuple((0,*z[1:])) for z in pair)
    q=field.rational
    attempts=[]
    products=0
    for method in (("squares","ratio") if mode=="fallback" else (mode,)):
        prior=field.calls
        prior_products=products
        try:
            if method=="squares":
                lhs=q(2,a,a)
                rhs=q(2,q(2,b,b),field.D)
            else:
                ratio=q(3,a,b)
                lhs,rhs=q(2,ratio,ratio),field.D

            _,_,adder,enable=field.backend
            l,o1=product_bits(lhs[1][None],rhs[2][None],adder,enable)
            r,o2=product_bits(rhs[1][None],lhs[2][None],adder,enable)
            products+=2
            if o1.any() or o2.any():
                raise Unsupported("radical_comparison_product_error")
            rel=compare_lanes(l,r,field.tables)[0]
            if rel==1:
                # Nonzero opposing coefficients cannot cancel for nonsquare D.
                raise Unsupported("radical_impossible_cancellation")
            result=_same_sign(u if rel==2 else v)
        except Unsupported as err:
            why=str(err)
            attempts.append(dict(method=method,status="refused",reason=why,calls=field.calls-prior,
                                 comparison_products=products-prior_products))
            if mode=="fallback" and method=="squares" and why=="overflow":
                continue
            return _out(start,field,reason=why,method=method,products=products,attempts=attempts)
        attempts.append(dict(method=method,status="ok",reason=None,calls=field.calls-prior,
                             comparison_products=products-prior_products))
        return _out(start,field,sign=result,method=method,products=products,attempts=attempts)
    raise AssertionError("no selected radical order route")


def compare(field, lhs, rhs, *, mode="fallback"):
    """Sign of lhs-rhs, refusing if the bounded rational difference cannot fit."""
    if mode not in MODES:
        raise ValueError("unknown radical ordering mode")
    start=field.calls
    try:
        _valid(field,lhs); _valid(field,rhs)
        if field.equal(lhs,rhs):
            return _out(start,field,sign=0,method="identical")
        delta=field.sub(lhs,rhs)
    except Unsupported as err:
        return _out(start,field,reason=str(err),method="difference")
    difference_calls=field.calls-start
    res=sign(field,delta,mode=mode)
    res["difference_calls"]=difference_calls
    res["calls"]=field.calls-start
    return res
