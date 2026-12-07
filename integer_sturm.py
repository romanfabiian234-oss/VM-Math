"""Primitive signed pseudo-remainders for exact sign-variation certificates."""
from rational_sign import scale_primitive,deriv,sign


def pseudo(a,b):
    if not b:
        raise ZeroDivisionError("zero polynomial")
    a=scale_primitive(a)
    b=scale_primitive(b)
    m=len(b)
    while len(a)>=m:
        pivot=b[-1]
        shift=len(a)-m
        lead=a[-1]*sign(pivot)
        scale=abs(pivot)
        dense=[v*scale for v in a]
        for j,v in enumerate(b):
            dense[shift+j]-=lead*v
        a=scale_primitive(dense)
    return a


def build(square_free):
    p=scale_primitive(square_free)
    if len(p)<2:
        return (p,) if p else ()
    out=[p,scale_primitive(deriv(p))]
    while len(out[-1])>1:
        r=pseudo(out[-2],out[-1])
        if not r:
            raise ValueError("square-free polynomial required")
        out.append(tuple(-v for v in r))
    return tuple(out)
