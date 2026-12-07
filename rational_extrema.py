"""Separate removable holes, one-sided infinities and finite extrema enclosures."""
from dataclasses import dataclass
from fractions import Fraction as Q
from rational_sign import (input_poly,pgcd,divrem,deriv,multiply,scale_primitive,squarefree,
                           sturm,value,variation,isolate,split_safe,sign,trim)
from polynomial_extrema import interval_product,taylor_box,horner_box


@dataclass(frozen=True)
class RationalRange:
    kind:str
    minimum:tuple|None=None
    maximum:tuple|None=None
    holes:tuple=()
    infinities:tuple=()
    critical:tuple=()
    steps:int=0
    pole_spans:tuple=()


def subtract(a,b):
    return trim(tuple((a[i] if i<len(a) else 0)-(b[i] if i<len(b) else 0)
                      for i in range(max(len(a),len(b)))))


def reduce(n,d):
    if not n:
        return (), (1,)
    g=pgcd(n,d)
    p,rp=divrem(n,g)
    q,rq=divrem(d,g)
    if rp or rq:
        raise ArithmeticError("invalid rational reduction")
    return p,q


def roots_in(f,lo,hi):
    """Return internal isolators and explicit endpoint membership."""
    if len(f)<2:
        return ()
    master=squarefree(multiply(multiply(f,(-lo,1)),(-hi,1)))
    boxes,_=isolate(master,eps=Q(1,128),homogeneous=True)
    if boxes is None:
        raise OverflowError("root isolation limit")
    return tuple((l,r,lo if l<lo<r else hi if l<hi<r else None) for l,r in boxes
                 if (lo<=l<r<=hi or l<lo<r and not value(f,lo) or
                     l<hi<r and not value(f,hi)))


def ratio_box(a,b,l,r,form):
    f=taylor_box if form=="taylor" else horner_box
    u,v=f(b,l,r)
    if u<=0<=v:
        return None
    return interval_product(f(a,l,r),(1/v,1/u))


def rational_range(p,q,lo,hi,*,error=Q(1,10**6),cap=8000,form="taylor"):
    if type(lo) not in (Q,int) or type(hi) not in (Q,int) or lo>hi:
        raise ValueError("ordered rational interval required")
    if not 1<=cap<=12000 or not 0<error<=1 or form not in ("taylor","horner"):
        raise ValueError("range budget")
    lo,hi=Q(lo),Q(hi)
    p,q=input_poly(p),input_poly(q)
    if not q or lo==hi and not value(q,lo):
        return RationalRange("empty_domain")
    if lo==hi:
        v=value(p,lo)/value(q,lo)
        return RationalRange("enclosed",(v,v),(v,v))
    u,v=reduce(p,q)
    try:
        original=roots_in(q,lo,hi)
        # Pole sign brackets are isolated against numerator roots as well.
        genuine=sturm(v)
        every=roots_in(multiply(multiply(v,u or (1,)),q),lo,hi)
    except OverflowError:
        return RationalRange("resource_bound")
    holes=tuple((a,b,at) for a,b,at in original if variation(genuine,a)==variation(genuine,b))
    infinity=set()
    spikes=[]
    for left,right,at in every:
        if variation(genuine,left)==variation(genuine,right):
            continue
        spikes.append((left,right,at))
        if at!=lo:
            infinity.add(sign(value(u,left))*sign(value(v,left)))
        if at!=hi:
            infinity.add(sign(value(u,right))*sign(value(v,right)))
    if infinity:
        if 0 in infinity:
            raise ArithmeticError("singularity sign not certified")
        return RationalRange("singular",holes=holes,infinities=tuple(sorted(infinity)),pole_spans=tuple(spikes))
    c=subtract(multiply(deriv(u),v),multiply(u,deriv(v)))
    onends=(value(u,lo)/value(v,lo),value(u,hi)/value(v,hi))
    td=sturm(c)
    if not td:
        return RationalRange("enclosed",(onends[0],)*2,(onends[0],)*2,holes)
    try:
        boxes=roots_in(c,lo,hi)
    except OverflowError:
        return RationalRange("resource_bound")
    tips=[]
    scored=[(x,x) for x in onends]
    work=0
    master=squarefree(c)
    for l,r,cut in boxes:
        if cut is not None:
            continue
        while True:
            finish=ratio_box(u,v,l,r,form)
            if finish is not None and finish[1]-finish[0]<=error:
                tips.append((l,r))
                scored.append(finish)
                break
            s=split_safe(master,l,r,homogeneous=True)
            if variation(td,l,homogeneous=True)>variation(td,s,homogeneous=True):
                r=s
            else:
                l=s
            work+=1
            if work>=cap:
                return RationalRange("resource_bound",steps=work)
    return RationalRange("enclosed",
                         (min(x for x,y in scored),min(y for x,y in scored)),
                         (max(x for x,y in scored),max(y for x,y in scored)),holes,(),
                         tuple(tips),work)


def interior_count(f,lo,hi):
    p=squarefree(f)
    for t in (lo,hi):
        if len(p)>1 and not value(p,t):
            p,r=divrem(p,(-t,1))
            if r:
                raise ArithmeticError("unexpected endpoint divisor")
    seq=sturm(p)
    return variation(seq,lo,homogeneous=True)-variation(seq,hi,homogeneous=True)


def check_root_list(f,boxes,lo,hi,*,endpoints):
    if not f:
        return not boxes
    seq=sturm(f)
    total=interior_count(f,lo,hi)
    if endpoints:
        total+=int(not value(f,lo))+int(not value(f,hi))
    if len(boxes)!=total:
        return False
    previous=None
    for a,b,point in boxes:
        if a>=b or previous is not None and a<previous or not value(f,a) or not value(f,b):
            return False
        if variation(seq,a,homogeneous=True)-variation(seq,b,homogeneous=True)!=1:
            return False
        if point is None:
            if not lo<=a<b<=hi:
                return False
        elif not(endpoints and point in (lo,hi) and a<point<b and not value(f,point)):
            return False
        previous=b
    return True


def verify_range(numerator,denominator,lo,hi,out,*,form="taylor"):
    n,d=input_poly(numerator),input_poly(denominator)
    lo,hi=Q(lo),Q(hi)
    if lo>hi or form not in ("horner","taylor"):
        return False
    if out.kind=="empty_domain":
        return (not d or lo==hi and not value(d,lo)) and out.minimum is None and out.maximum is None and not (
                out.holes or out.infinities or out.critical or out.pole_spans)
    if not d or out.kind not in ("singular","enclosed"):
        return False
    if lo==hi:
        h=value(d,lo)
        return bool(h) and out.kind=="enclosed" and out.minimum==out.maximum==(value(n,lo)/h,)*2
    p,q=reduce(n,d)
    both=tuple(sorted((*out.holes,*out.pole_spans)))
    if not check_root_list(d,both,lo,hi,endpoints=True):
        return False
    if not check_root_list(q,out.pole_spans,lo,hi,endpoints=True):
        return False
    if out.kind=="singular":
        if not out.pole_spans or out.minimum is not None or out.maximum is not None:
            return False
        sp=sturm(p)
        directions=set()
        for l,r,at in out.pole_spans:
            if not value(p,l) or not value(p,r) or variation(sp,l)!=variation(sp,r):
                return False
            if at!=lo:
                directions.add(sign(value(p,l))*sign(value(q,l)))
            if at!=hi:
                directions.add(sign(value(p,r))*sign(value(q,r)))
        return tuple(sorted(directions))==out.infinities and 0 not in directions
    if out.pole_spans or out.infinities:
        return False
    c=subtract(multiply(deriv(p),q),multiply(p,deriv(q)))
    if not check_root_list(c,tuple((l,r,None) for l,r in out.critical),lo,hi,endpoints=False):
        return False
    cells=[]
    for x in (lo,hi):
        if not value(q,x):
            return False
        v=value(p,x)/value(q,x)
        cells.append((v,v))
    for l,r in out.critical:
        z=ratio_box(p,q,l,r,form)
        if z is None:
            return False
        cells.append(z)
    return (out.minimum,out.maximum)==((min(x for x,y in cells),min(y for x,y in cells)),
                                      (max(x for x,y in cells),max(y for x,y in cells)))
