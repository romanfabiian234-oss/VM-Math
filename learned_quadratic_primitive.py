"""Optional learned integer-coefficient rescaling, certifying reconstruction."""
import numpy as np

from discrete_fraction_runtime import presence
from discrete_gcd_runtime import execute as learned_gcd
from expression_eval import Unsupported


def strip_integer_factor(coefficients,backend,alu):
    """Return exact scaled registers, plus auditable bytes of the common factor.

    No conversion of coefficient values to host scalar arithmetic. A caller
    must not normalize domain constraints: only the cross equation is rescaled.
    `alu` denotes the existing bounded learned four-op rational entry point.
    """
    if len(coefficients)!=3:raise ValueError("expected quadratic coefficient tuple")
    w=coefficients[0][1].shape[-1]
    one=np.zeros(w,dtype=np.uint8);one[-1]=1
    table=backend[0]
    note=dict(status="unchanged_noninteger",gcd_calls=0,factor=None)
    if any(not np.array_equal(c[2],one) for c in coefficients):
        return coefficients,note
    factor=coefficients[0][1][None].copy()
    if not presence(factor,table)[0]:raise Unsupported("primitive_zero_leading")
    for u in coefficients[1:]:
        if np.array_equal(factor[0],one):
            break
        if presence(u[1][None],table)[0] and not np.array_equal(u[1],factor[0]):
            g,s,_=learned_gcd(factor,u[1][None],table);note["gcd_calls"]+=1
            if s[0]!=1 or not presence(g,table)[0]:raise Unsupported("primitive_gcd_failure")
            factor=g
    sf=(0,factor[0],one.copy())
    note.update(status="unchanged_unit",factor=sf)
    if np.array_equal(sf[1],one):
        return coefficients,note
    res=[]
    for c in coefficients:
        z=alu(3,c,sf,("cross_primitive_divide",))
        if not np.array_equal(z[2],one):
            raise Unsupported("primitive_not_exact_integer")
        rebuilt=alu(2,z,sf,("cross_primitive_rebuild",))
        if (rebuilt[0]!=c[0] or any(not np.array_equal(a,b) for a,b in zip(rebuilt[1:],c[1:],strict=True))):
            raise Unsupported("primitive_reconstruction_failure")
        res.append(z)
    note.update(status="scaled",normalized=tuple(res))
    return tuple(res),note
