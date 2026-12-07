"""Conjunctions of rational signs, with exact domain endpoint semantics."""
from dataclasses import dataclass
from fractions import Fraction as Q
from rational_sign import (OPS,Boundary,Certificate,degree_bound,input_poly,
                           isolate,multiply,sign,squarefree,sturm,value,variation)


@dataclass(frozen=True)
class Rule:
    numerator:tuple
    denominator:tuple
    op:str


@dataclass(frozen=True)
class Window:
    lo:Q|None=None
    hi:Q|None=None
    left_closed:bool=False
    right_closed:bool=False


def normalize(rules,window):
    if not 1<=len(rules)<=6:
        raise ValueError("bounded conjunction")
    norm=tuple((input_poly(r.numerator),input_poly(r.denominator),r.op) for r in rules)
    if any(op not in OPS for _,_,op in norm):
        raise ValueError("supported relation")
    lo,hi=window.lo,window.hi
    if any(v is not None and type(v) not in (Q,int) for v in (lo,hi)):
        raise ValueError("exact bound")
    if lo is not None and hi is not None and lo>hi:
        raise ValueError("reversed bounds")
    if (type(window.left_closed) is not bool or type(window.right_closed) is not bool
        or lo is None and window.left_closed or hi is None and window.right_closed):
        raise ValueError("infinite endpoint cannot be closed")
    if not all(d for _,d,_ in norm):
        return norm,()
    if lo is not None and lo==hi and not (window.left_closed and window.right_closed):
        return norm,()
    master=(1,)
    for z in (*(p for p,d,_ in norm if p),*(d for p,d,_ in norm),
              *((-v,1) for v in (lo,hi) if v is not None)):
        master=squarefree(multiply(master,z))
        if len(master)>25:
            raise OverflowError("combined degree bound")
    return norm,master


def eval_region(norm,window,boxes):
    def at(x):
        return all(value(q,x) and sign(value(p,x))*sign(value(q,x)) in OPS[op]
                   for p,q,op in norm)
    def valid_interior(x):
        return (window.lo is None or x>window.lo) and (window.hi is None or x<window.hi)
    bank=[(p,q,op,sturm(p),sturm(q)) for p,q,op in norm]
    endpoints=[]
    accepted=[]
    for l,h in boxes:
        lower=window.lo is not None and l<window.lo<h
        upper=window.hi is not None and l<window.hi<h
        outside_lo=window.lo is not None and h<=window.lo
        outside_hi=window.hi is not None and l>=window.hi
        if lower and upper and window.lo!=window.hi:
            raise ArithmeticError("two distinct boundaries in one box")
        yes=not (outside_lo or outside_hi or
                 lower and not window.left_closed or upper and not window.right_closed)
        pole=False
        for p,q,op,sp,sq in bank:
            if variation(sq,l,homogeneous=True)>variation(sq,h,homogeneous=True):
                yes=False
                pole=True
            elif not p or variation(sp,l,homogeneous=True)>variation(sp,h,homogeneous=True):
                yes&=0 in OPS[op]
            else:
                yes&=sign(value(p,l))*sign(value(q,l)) in OPS[op]
        endpoints.append(Boundary(l,h,"pole" if pole else "cut" if lower or upper else "zero"))
        accepted.append(bool(yes))
    if boxes:
        points=(boxes[0][0]-1,*((a[1]+b[0])/2 for a,b in zip(boxes,boxes[1:])),
                boxes[-1][1]+1)
    else:
        points=(Q(0),)
    cells=tuple(valid_interior(t) and at(t) for t in points)
    return tuple(endpoints),cells,tuple(accepted)


def region(rules,window=Window(),*,cap=4096):
    norm,master=normalize(rules,window)
    if not master:
        return Certificate("empty_domain")
    boxes,steps=isolate(master,cap=cap,homogeneous=True)
    if boxes is None:
        return Certificate("resource_bound",splits=steps)
    return Certificate("exact",*eval_region(norm,window,boxes),splits=steps)


def check(rules,window,cert):
    norm,master=normalize(rules,window)
    if not master:
        return cert.status=="empty_domain" and not (cert.roots or cert.intervals or cert.selected_roots)
    if cert.status!="exact":
        return False
    left=-degree_bound(master)
    right=-left
    seq=sturm(master)
    roots=len(cert.roots)
    if roots!=variation(seq,left)-variation(seq,right):
        return False
    boxes=[]
    for s in cert.roots:
        if not left<=s.lo<s.hi<=right or not value(master,s.lo) or not value(master,s.hi):
            return False
        if variation(seq,s.lo)-variation(seq,s.hi)!=1:
            return False
        boxes.append((s.lo,s.hi))
        left=s.hi
    return (cert.roots,cert.intervals,cert.selected_roots)==eval_region(norm,window,boxes)
