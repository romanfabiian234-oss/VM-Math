"""Opt-in bounded exact ordering of learned quadratic-field registers."""
import numpy as np

from discrete_fraction_runtime import compare_lanes, presence
from discrete_rational_runtime import product_bits,add_bits
from discrete_gcd_runtime import subtract_lanes
from expression_eval import Unsupported
from fused_row_scratch import _wide_product


MODES = ("squares", "ratio", "fallback", "wide", "fallback_wide")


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


def _cross_order(a,b,field,cap=None):
    """Compare a² vs b²D with exact learned integer scratch, not stored rationals."""
    _,_,adder,enable=field.backend
    max_bits=5*field.width if cap is None else cap
    count=0
    peak=1

    def trim(z):
        active=np.flatnonzero(z[0])
        return z[:,active[0]:] if len(active) else z[:,-1:]

    def product(factors):
        nonlocal count,peak
        work=np.ones((1,1),dtype=np.uint8)
        for z in factors:
            q=trim(z[None].astype(np.uint8,copy=False))
            if q.shape[1]==1 and q[0,0]==1:
                continue
            if work.shape[1]==1 and work[0,0]==1:
                work=q
                continue
            if q.shape[1]+work.shape[1]>max_bits:
                raise Unsupported("radical_order_scratch_overflow")
            work,c=_wide_product(work,q,adder,enable)
            count+=1
            peak=max(peak,work.shape[1])
            if c.any():
                raise Unsupported("radical_comparison_product_error")
            work=trim(work)
        return work

    l=product((a[1],a[1],b[2],b[2],field.D[2]))
    r=product((b[1],b[1],a[2],a[2],field.D[1]))
    width=max(l.shape[1],r.shape[1])
    l,r=(np.pad(q,((0,0),(width-q.shape[1],0))) for q in (l,r))
    return compare_lanes(l,r,field.tables)[0],count,peak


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
    modes={"fallback":("squares","ratio"),"fallback_wide":("squares","ratio","wide")}
    for method in modes.get(mode,(mode,)):
        prior=field.calls
        prior_products=products
        try:
            if method=="wide":
                rel,n,peak=_cross_order(a,b,field)
                products+=n
                if rel==1:
                    raise Unsupported("radical_impossible_cancellation")
                result=_same_sign(u if rel==2 else v)
                attempts.append(dict(method=method,status="ok",reason=None,calls=field.calls-prior,
                                     comparison_products=n,scratch_peak_bits=peak))
                return _out(start,field,sign=result,method=method,products=products,attempts=attempts)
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
            if method!=modes.get(mode,(mode,))[-1] and why=="overflow":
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


def compare_rational_bound(field,lhs,bound):
    """Compare u+v√D to a rational endpoint without a stored wider u-endpoint.

    All exact temporaries are bounded by 7*width+2, and only a sign is
    returned. No subtraction result above the normal width becomes a stored
    learned rational number.
    """
    start=field.calls
    products=0
    try:
        _valid(field,lhs)
        field._valid_scalar(bound)
        u,v=lhs
        _,_,adder,enable=field.backend
        left,c1=product_bits(u[1][None],bound[2][None],adder,enable)
        right,c2=product_bits(bound[1][None],u[2][None],adder,enable)
        products+=2
        if c1.any() or c2.any():raise Unsupported("wide_difference_product_error")
        if u[0]!=bound[0]:
            magnitude,carry=add_bits(left,right,adder)
            s=int(u[0])
        else:
            order=compare_lanes(left,right,field.tables)[0]
            if order==1:
                magnitude=np.zeros_like(left);carry=np.zeros(1,dtype=np.uint8);s=0
            else:
                a,b=(left,right) if order==2 else (right,left)
                magnitude,carry=subtract_lanes(a,b,field.tables.sub)
                s=int(u[0] if order==2 else 1-u[0])
        if carry.any():raise Unsupported("wide_difference_add_sub_error")
        zero_u=not presence(magnitude,field.tables)[0]
        zero_v=field._zero(v)
        if zero_u or zero_v:
            sign0=0 if zero_u and zero_v else _same_sign(v if zero_u else (s,))
            return _out(start,field,sign=sign0,method="wide_bound_axis",products=products)
        if s==v[0]:
            return _out(start,field,sign=_same_sign(v),method="wide_bound_same_sign",products=products)
        dd,carry=product_bits(u[2][None],bound[2][None],adder,enable)
        products+=1
        if carry.any() or not presence(dd,field.tables)[0]:
            raise Unsupported("wide_difference_invalid_denominator")
        rel,n,peak=_cross_order((s,magnitude[0],dd[0]),v,field,cap=7*field.width+2)
        products+=n
        if rel==1:raise Unsupported("radical_impossible_cancellation")
        sign0=_same_sign((s,) if rel==2 else v)
        return _out(start,field,sign=sign0,method="wide_bound_cross",products=products,
                    attempts=[dict(method="wide_bound_cross",status="ok",scratch_peak_bits=peak)])
    except Unsupported as e:
        return _out(start,field,reason=str(e),method="wide_bound",products=products)
