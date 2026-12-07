"""Rigorous extrema enclosures on rational closed intervals."""
from dataclasses import dataclass
from fractions import Fraction as Q
from math import comb
from rational_sign import (deriv,input_poly,isolate,
                           multiply,split_safe,squarefree,sturm,value,variation)


@dataclass(frozen=True)
class Extremes:
    status:str
    minimum:tuple|None=None
    maximum:tuple|None=None
    critical:tuple=()
    refinements:int=0


def interval_product(a,b):
    xs=tuple(x*y for x in a for y in b)
    return min(xs),max(xs)


def horner_box(p,left,right):
    out=(Q(0),Q(0))
    for c in reversed(p):
        a,b=interval_product(out,(left,right))
        out=(a+c,b+c)
    return out


def taylor_box(p,left,right):
    center=(left+right)/2
    radius=(right-left)/2
    lo=hi=value(p,center)
    pow_radius=Q(1)
    for k in range(1,len(p)):
        level=sum(Q(comb(i,k))*p[i]*center**(i-k) for i in range(k,len(p)))
        pow_radius*=radius
        v=level*pow_radius
        if k%2:
            lo-=abs(v)
            hi+=abs(v)
        else:
            lo+=min(Q(0),v)
            hi+=max(Q(0),v)
    return lo,hi


def stationary_box(p,left,right):
    """Use a certified stationary point and a bound on the second derivative."""
    center=(left+right)/2
    radius=(right-left)/2
    second=horner_box(deriv(deriv(p)),left,right)
    delta=max(map(abs,second))*radius*radius/2
    v=value(p,center)
    return v-delta,v+delta


BOXES={"taylor":taylor_box,"horner":horner_box,"stationary":stationary_box}


def bounds(p,critical,lo,hi,*,form):
    f=BOXES[form]
    return ((value(p,lo),)*2,(value(p,hi),)*2,
            *(f(p,a,b) for a,b in critical))


def isolate_over(p,lo,hi):
    roots=deriv(p)
    union=squarefree(multiply(multiply(roots,(-lo,1)),(-hi,1)))
    if not roots:
        return (),union
    aug,steps=isolate(union,eps=Q(1,256),homogeneous=True)
    if aug is None:
        return None,union
    return tuple((l,r) for l,r in aug if lo<=l<r<=hi),union


def extrema(p,lo,hi,*,error=Q(1,10**7),form="taylor",cap=5000):
    if type(lo) not in (Q,int) or type(hi) not in (Q,int) or not lo<=hi:
        raise ValueError("ordered rational interval")
    if not 1<=cap<=12000 or form not in BOXES or not 0<error<=1:
        raise ValueError("bounded extrema")
    p=input_poly(p)
    lo,hi=Q(lo),Q(hi)
    if lo==hi or len(p)<2:
        tile=(value(p,lo),)*2
        return Extremes("enclosed",tile,tile)
    boxes,master=isolate_over(p,lo,hi)
    if boxes is None:
        return Extremes("resource_bound")
    t=sturm(master)
    f=BOXES[form]
    accepted=[]
    work=0
    for a,b in boxes:
        while True:
            u,v=f(p,a,b)
            if v-u<=error:
                accepted.append((a,b))
                break
            mid=split_safe(master,a,b,homogeneous=True)
            if variation(t,a,homogeneous=True)>variation(t,mid,homogeneous=True):
                b=mid
            else:
                a=mid
            work+=1
            if work>=cap:
                return Extremes("resource_bound",refinements=work)
    cells=bounds(p,accepted,lo,hi,form=form)
    return Extremes("enclosed",(min(x for x,y in cells),min(y for x,y in cells)),
                    (max(x for x,y in cells),max(y for x,y in cells)),
                    tuple(accepted),work)


def check_extrema(p,lo,hi,cert,*,form="taylor"):
    if cert.status!="enclosed" or form not in BOXES:
        return False
    p=input_poly(p)
    if lo==hi or len(p)<2:
        y=(value(p,lo),)*2
        return cert.minimum==cert.maximum==y and not cert.critical
    dp=squarefree(deriv(p))
    # Remove any exact endpoint root from the derivative before counting interior roots.
    from rational_sign import divrem
    for end in (lo,hi):
        if dp and not value(dp,end):
            quotient,remainder=divrem(dp,(-end,1))
            if remainder:
                return False
            dp=squarefree(quotient)
    t=sturm(dp)
    if len(cert.critical)!=variation(t,lo)-variation(t,hi):
        return False
    prev=lo
    for l,r in cert.critical:
        if not prev<=l<r<=hi or not value(dp,l) or not value(dp,r):
            return False
        if variation(t,l)-variation(t,r)!=1:
            return False
        prev=r
    ww=bounds(p,cert.critical,Q(lo),Q(hi),form=form)
    return (cert.minimum,cert.maximum)==((min(x for x,y in ww),min(y for x,y in ww)),
                                       (max(x for x,y in ww),max(y for x,y in ww)))
