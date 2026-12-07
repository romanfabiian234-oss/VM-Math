"""Certified sign cells for one-variable rational inequalities."""
from dataclasses import dataclass
from fractions import Fraction as Q
from math import gcd,lcm

OPS={"<":(-1,),"<=":(-1,0),">":(1,),">=":(0,1),"==":(0,),"!=":(-1,1)}


@dataclass(frozen=True)
class Boundary:
    lo:Q
    hi:Q
    kind:str


@dataclass(frozen=True)
class Certificate:
    status:str
    roots:tuple=()
    intervals:tuple=()
    selected_roots:tuple=()
    splits:int=0


def trim(p):
    p=list(p)
    while p and not p[-1]:
        p.pop()
    return tuple(p)


def input_poly(p):
    p=tuple(p)
    if len(p)>13 or any(type(x) not in (int,Q) for x in p):
        raise ValueError("bounded rational coefficients in increasing degree")
    p=tuple(Q(x) for x in p)
    if any(max(x.numerator.bit_length(),x.denominator.bit_length())>128 for x in p):
        raise OverflowError("coefficient bound")
    return trim(p)


def scale_primitive(p):
    p=trim(p)
    if not p:
        return p
    ds=lcm(*(Q(x).denominator for x in p))
    a=tuple(int(Q(v)*ds) for v in p)
    u=gcd(*a)
    z=tuple(v//u for v in a)
    if any(abs(v).bit_length()>4096 for v in z):
        raise OverflowError("polynomial growth cap")
    return z


def multiply(a,b):
    if not a or not b:
        return ()
    out=[0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            out[i+j]+=x*y
    return trim(out)


def divrem(a,b):
    if not b:
        raise ZeroDivisionError("zero polynomial")
    p=list(map(Q,a))
    q=[Q(0)]*max(0,len(a)-len(b)+1)
    while len(p)>=len(b):
        d=len(p)-len(b)
        z=p[-1]/b[-1]
        q[d]=z
        for j,v in enumerate(b):
            p[j+d]-=z*v
        p=list(trim(p))
    return trim(q),tuple(p)


def pgcd(a,b):
    a,b=scale_primitive(a),scale_primitive(b)
    while b:
        _,r=divrem(a,b)
        a,b=b,scale_primitive(r)
    return a


def deriv(p):
    return tuple(i*a for i,a in enumerate(p) if i)


def squarefree(p):
    if len(p)<2:
        return scale_primitive(p)
    g=pgcd(p,deriv(p))
    q,r=divrem(p,g)
    if r:
        raise ArithmeticError("non-dividing gcd")
    return scale_primitive(q)


def value(a,x):
    z=Q(0)
    for v in reversed(a):
        z=z*x+v
    return z


def sign(v):
    return (v>0)-(v<0)


def sturm(p):
    p=squarefree(p)
    if len(p)<2:
        return (p,) if p else ()
    seq=[p,scale_primitive(deriv(p))]
    while len(seq[-1])>1:
        _,r=divrem(seq[-2],seq[-1])
        if not r:
            break
        seq.append(scale_primitive(-x for x in r))
    return tuple(seq)


def homogeneous_sign(p,x):
    """Exact sign of integer-coefficient p(a/b), b>0, without Fraction gcds."""
    if not p:
        return 0
    x=Q(x)
    a,b=x.numerator,x.denominator
    v=p[-1]
    den=1
    for c in reversed(p[:-1]):
        den*=b
        v=v*a+c*den
    return sign(v)


def variation(seq,x,*,homogeneous=False):
    signs=[homogeneous_sign(p,x) if homogeneous else sign(value(p,x)) for p in seq]
    signs=[s for s in signs if s]
    return sum(a!=b for a,b in zip(signs,signs[1:]))


def degree_bound(p):
    if len(p)<2:
        return Q(1)
    return Q(2)+max((abs(Q(x,p[-1])) for x in p[:-1]),default=Q(0))


def split_safe(p,l,r,*,homogeneous=False):
    f=homogeneous_sign if homogeneous else value
    mid=(l+r)/2
    if f(p,mid):
        return mid
    n=len(p)+1
    for k in range(1,n):
        d=l+(r-l)*Q(k,n)
        if f(p,d):
            return d
    raise ArithmeticError("too many splitting roots")


def isolate(master,*,eps=Q(1,64),cap=4096,homogeneous=False):
    if not 1<=cap<=16000 or not 0<eps<=1:
        raise ValueError("bounded isolation")
    seq=sturm(master)
    m=degree_bound(master)
    a,b=variation(seq,-m,homogeneous=homogeneous),variation(seq,m,homogeneous=homogeneous)
    pending=[(-m,m,a,b)]
    result=[]
    count=0
    while pending:
        l,r,vl,vr=pending.pop()
        size=vl-vr
        if size==0:
            continue
        if size==1 and r-l<=eps:
            result.append((l,r))
            continue
        count+=1
        if count>cap:
            return None,count-1
        mid=split_safe(master,l,r,homogeneous=homogeneous)
        v=variation(seq,mid,homogeneous=homogeneous)
        pending.extend(((mid,r,v,vr),(l,mid,vl,v)))
    return tuple(result),count


def classify(p,q,comparison,intervals):
    sd=sturm(q)
    roots=[]
    for lo,hi in intervals:
        roots.append(Boundary(lo,hi,"pole" if variation(sd,lo)>variation(sd,hi) else "zero"))
    gaps=[]
    if not roots:
        samples=(Q(0),)
    else:
        mids=tuple((l.hi+r.lo)/2 for l,r in zip(roots,roots[1:]))
        samples=(roots[0].lo-1,*mids,roots[-1].hi+1)
    for z in samples:
        den=value(q,z)
        if not den:
            raise ArithmeticError("sample lies on excluded pole")
        gaps.append(sign(value(p,z))*sign(den) in OPS[comparison])
    selected=tuple(x.kind=="zero" and 0 in OPS[comparison] for x in roots)
    return tuple(roots),tuple(gaps),selected


def inequality(numerator,denominator,comparison,*,eps=Q(1,64),cap=4096):
    n,d=input_poly(numerator),input_poly(denominator)
    if comparison not in OPS:
        raise ValueError("explicit comparison")
    if not d:
        return Certificate("empty_domain")
    # Never cancel poles. Distinct roots of the union form the cell boundaries.
    master=squarefree(multiply(n or (1,),d))
    intervals,work=isolate(master,eps=eps,cap=cap)
    if intervals is None:
        return Certificate("resource_bound",splits=work)
    return Certificate("exact",*classify(n,d,comparison,intervals),splits=work)


def verify_certificate(numerator,denominator,comparison,cert):
    if comparison not in OPS:
        return False
    p,q=input_poly(numerator),input_poly(denominator)
    if cert.status=="empty_domain":
        return not q and not (cert.roots or cert.intervals or cert.selected_roots)
    if cert.status!="exact" or not q:
        return False
    master=squarefree(multiply(p or (1,),q))
    seq=sturm(master)
    bound=degree_bound(master)
    total=variation(seq,-bound)-variation(seq,bound)
    if total!=len(cert.roots):
        return False
    intervals=[]
    prev=-bound
    for t in cert.roots:
        if not prev<=t.lo<t.hi<=bound or not value(master,t.lo) or not value(master,t.hi):
            return False
        if variation(seq,t.lo)-variation(seq,t.hi)!=1:
            return False
        intervals.append((t.lo,t.hi))
        prev=t.hi
    return (cert.roots,cert.intervals,cert.selected_roots)==classify(p,q,comparison,intervals)
