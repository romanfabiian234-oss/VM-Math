"""Exact bounded comparison across two learned quadratic fields."""
import numpy as np

from experimental_neural_radical_interval import rational_compare
from expression_eval import Unsupported
from learned_radical_field import RadicalField
from learned_radical_order import compare, compare_rational_bound, sign


def _compatible(a,b):
    if a.width!=b.width or not np.array_equal(a.routes,b.routes):
        return False
    lhs,rhs=a.backend,b.backend
    if lhs is rhs:
        return True
    return (all(np.array_equal(x,y) for x,y in zip(lhs[1:],rhs[1:],strict=True))
            and all(np.array_equal(getattr(lhs[0],k),getattr(rhs[0],k))
                    for k in ("cmp","seen","dispatch","sub")))


def compare_crossfields(left, field_d, right, field_e):
    """Return the sign of p+q√d-r-s√e; never materialize an approximate value."""
    if not isinstance(field_d,RadicalField) or not isinstance(field_e,RadicalField):
        raise ValueError("expected two learned radical fields")
    fields=(field_d,) if field_d is field_e else (field_d,field_e)
    start=sum(f.calls for f in fields)
    products=0
    method="input"

    def out(s=None, reason=None):
        return dict(status="ok" if reason is None else "refused",sign=s,reason=reason,
                    calls=sum(f.calls for f in fields)-start,comparison_products=products,method=method)

    def checked(result):
        nonlocal products
        products+=result["comparison_products"]
        if result["status"]!="ok":
            raise Unsupported(result["reason"])
        return result["sign"]

    try:
        if not _compatible(field_d,field_e):
            raise Unsupported("incompatible_radical_fields")
        if any(not isinstance(x,(tuple,list)) or len(x)!=2 for x in (left,right)):
            raise ValueError("expected pairs of rational field registers")
        p,q=left
        r,s=right
        for field,pair in ((field_d,left),(field_e,right)):
            for value in pair:
                field._valid_scalar(value)

        q0,s0=field_d._zero(q),field_e._zero(s)
        if q0 and s0:
            method="rational"
            z,n=rational_compare(p,r,field_d.backend)
            products+=n
            return out(z)
        if q0 or s0:
            method="rational_bound"
            z=checked(compare_rational_bound(field_e,right,p) if q0 else
                      compare_rational_bound(field_d,left,r))
            return out(-z if q0 else z)
        if field_d._same(field_d.D,field_e.D):
            method="same_field"
            return out(checked(compare(field_d,left,right,mode="fallback_wide")))

        method="opposing_terms"
        alu=field_d.rational
        u=field_d.zero_reg if field_d._same(p,r) else alu(1,p,r)
        sign_a=checked(sign(field_d,(u,q),mode="fallback_wide"))
        # B= -s√e; e is rigorously positive and s isn't zero on this path.
        sign_b=1 if s[0] else -1
        if sign_a==0 or sign_a==sign_b:
            return out(sign_b)

        method="opposing_squares"
        dd=alu(2,alu(2,q,q),field_d.D)
        ee=alu(2,alu(2,s,s),field_e.D)
        if field_d._zero(u):
            method="equal_rational_part"
            delta,n=rational_compare(dd,ee,field_d.backend)
            products+=n
        else:
            u_sq=alu(2,u,u)
            center=alu(1,alu(0,u_sq,dd),ee)
            uq=alu(2,u,q)
            twice_uq=alu(0,uq,uq)
            delta=checked(sign(field_d,(center,twice_uq),mode="fallback_wide"))
        return out(delta if sign_a>0 else -delta)
    except Unsupported as exc:
        return out(reason=str(exc))
