"""Sign sweep from odd-multiplicity roots; denominator holes remain excluded."""
from rational_sign import (Boundary,OPS,divrem,multiply,pgcd,scale_primitive,
                           sign,sturm,variation,deriv)


def quo(a,b):
    d,r=divrem(a,b)
    if r:
        raise ArithmeticError("non-dividing polynomial")
    return scale_primitive(d)


def odd_part(p):
    if len(p)<2:
        return (1,)
    c=pgcd(p,deriv(p))
    w=quo(p,c)
    out=(1,)
    i=1
    while len(w)>1:
        y=pgcd(w,c)
        f=quo(w,y)
        if i%2:
            out=scale_primitive(multiply(out,f))
        c=quo(c,y)
        w=y
        i+=1
    return out


def parity_classify(p,q,comparison,intervals):
    if not q:
        raise ValueError("nonempty domain polynomial")
    poles=sturm(q)
    # Whether there is a sign flip at the boundary is separate from its type.
    opaque=odd_part(multiply(p or (1,),q))
    flips=sturm(opaque)
    slope=sign(p[-1])*sign(q[-1])*(-1 if (len(p)+len(q))%2 else 1) if p else 0
    selections=[]
    signs=[slope in OPS[comparison]]
    bounds=[]
    for l,r in intervals:
        v=variation(poles,l,homogeneous=True)>variation(poles,r,homogeneous=True)
        flip=variation(flips,l,homogeneous=True)>variation(flips,r,homogeneous=True)
        if flip:
            slope=-slope
        signs.append(slope in OPS[comparison])
        bounds.append(Boundary(l,r,"pole" if v else "zero"))
        selections.append(not v and 0 in OPS[comparison])
    return tuple(bounds),tuple(signs),tuple(selections)
