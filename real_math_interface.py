"""Opt-in structured sign-region and rational extremum interface."""
from polynomial_region import Rule,Window,region,check
from rational_extrema import rational_range,verify_range
from optimal_value import test_value


def _poly(x,number):
    if not isinstance(x,list) or len(x)>13:
        raise ValueError("coefficient list in ascending order")
    return tuple(map(number,x))


def signs(x,number):
    if not isinstance(x["constraints"],list) or not 1<=len(x["constraints"])<=6:
        raise ValueError("one to six declared constraints")
    s=[]
    for g in x["constraints"]:
        if not isinstance(g,dict) or set(g)!={"numerator","denominator","op"}:
            raise ValueError("invalid rational constraint")
        s.append(Rule(_poly(g["numerator"],number),_poly(g["denominator"],number),g["op"]))
    kwargs=x.get("domain",{})
    if not isinstance(kwargs,dict) or set(kwargs)-{"lo","hi","left_closed","right_closed"}:
        raise ValueError("invalid domain")
    lo=None if kwargs.get("lo") is None else number(kwargs["lo"])
    hi=None if kwargs.get("hi") is None else number(kwargs["hi"])
    w=Window(lo,hi,kwargs.get("left_closed",False),kwargs.get("right_closed",False))
    try:
        p=region(s,w)
        if p.status=="resource_bound":
            return {"status":"unresolved","verified":False,"reason":"isolation limit"}
        if not check(s,w,p):
            return {"status":"unresolved","verified":False,"reason":"sign certificate failure"}
        return {"status":p.status,"verified":True,"open_cells":list(p.intervals),
                "boundaries":[{"bracket":[str(r.lo),str(r.hi)],"kind":r.kind,"included":b}
                              for r,b in zip(p.roots,p.selected_roots)]}
    except OverflowError:
        return {"status":"unresolved","verified":False,"reason":"degree or coefficient limit"}


def extremes(x,number):
    p,q=_poly(x["numerator"],number),_poly(x["denominator"],number)
    lo,hi=number(x["lo"]),number(x["hi"])
    if ("candidate" in x)!=("which" in x):
        raise ValueError("candidate requires its extremum type")
    if "candidate" in x:
        try:
            r=test_value(p,q,lo,hi,number(x["candidate"]),which=x["which"])
        except OverflowError:
            return {"status":"unresolved","verified":False}
        return {"status":r.status,"verified":r.status!="unresolved",
                "value":str(r.value) if r.value is not None else None,
                "attainment":r.attainment}
    try:
        r=rational_range(p,q,lo,hi)
        if r.kind=="resource_bound" or not verify_range(p,q,lo,hi,r):
            return {"status":"unresolved","verified":False}
    except OverflowError:
        return {"status":"unresolved","verified":False}
    fmt=lambda b: list(map(str,b)) if b is not None else None
    return {"status":r.kind,"verified":True,"minimum_enclosure":fmt(r.minimum),
            "maximum_enclosure":fmt(r.maximum),"holes":[fmt(a[:2]) for a in r.holes],
            "unbounded_directions":list(r.infinities)}
