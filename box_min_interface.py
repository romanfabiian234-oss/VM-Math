"""Opt-in rational bivariate polynomial minimization bridge."""
from fractions import Fraction as Q
from affine_box import minimize,verify
from affine_convex import minimize as convex_min,verify as convex_verify
from affine_slice_min import minimize as slice_min,verify as slice_verify
from box_dispatch import choose
from constrained_box import seek,check


def parse_poly(rows,number):
    if not isinstance(rows,list) or len(rows)>81:
        raise ValueError("bounded polynomial terms")
    out={}
    for row in rows:
        if (not isinstance(row,list) or len(row)!=3 or any(type(i) is not int or not 0<=i<=8
                                                         for i in row[:2])):
            raise ValueError("each term is [x_power, y_power, coefficient]")
        term=tuple(row[:2])
        if term in out:
            raise ValueError("duplicate term")
        out[term]=number(row[2])
    return out


def run(spec,number):
    x=spec["box"]
    if not isinstance(x,list) or len(x)!=2 or any(not isinstance(k,list) or len(k)!=2 for k in x):
        raise ValueError("two finite intervals required")
    box=tuple(tuple(map(number,k)) for k in x)
    p=parse_poly(spec["terms"],number)
    tol=number(spec.get("tolerance","1/1000"))
    budget=spec.get("budget",80)
    if type(budget) is not int or not 1<=budget<=128 or not Q(1,10**8)<=tol<=1:
        raise ValueError("bounded proof budget")
    guards=spec.get("constraints",[])
    if not isinstance(guards,list) or len(guards)>4:
        raise ValueError("up to four polynomial nonnegative constraints")
    cs=tuple(parse_poly(g,number) for g in guards)
    declared=spec.get("squares")
    if declared is not None and cs:
        raise ValueError("factored input branch does not support extra constraints")
    parts=None
    offset=Q(0)
    if declared is not None:
        if (not isinstance(declared,dict) or set(declared)!={"offset","parts"}
            or not isinstance(declared["parts"],list) or len(declared["parts"])>8):
            raise ValueError("bounded square certificate")
        offset=number(declared["offset"])
        out=[]
        for row in declared["parts"]:
            if not isinstance(row,dict) or set(row)!={"weight","terms"}:
                raise ValueError("invalid factor")
            out.append((number(row["weight"]),parse_poly(row["terms"],number)))
        parts=tuple(out)
    affine=bool(cs) and all(i+j<=1 for g in cs for i,j in g if g[i,j])
    quadratic=all(i+j<=2 for i,j in p if p[i,j])
    try:
        if affine and quadratic:
            b=minimize(p,box,cs)
            if not verify(p,box,cs,b):
                return {"status":"unresolved","verified":False,"reason":"affine candidate replay failed"}
            lo=hi=b.optimum
            pt=b.point
            route="constrained_quadratic"
            status="exact" if pt is not None else "infeasible"
            bad=False
        elif cs:
            thin=slice_min(p,box,cs,tol=tol) if affine else None
            if thin is not None:
                b=thin
                if not slice_verify(p,box,cs,b,tol=tol):
                    return {"status":"unresolved","verified":False,"reason":"slice replay failed"}
                lo,hi,pt=b.lo,b.hi,b.point
                route="constrained_slice"
            else:
                support=convex_min(p,box,cs,tol=tol) if affine else None
                if support is not None and support.status=="enclosed":
                    b=support
                    if not convex_verify(p,box,cs,b,tol=tol):
                        return {"status":"unresolved","verified":False,"reason":"support replay failed"}
                    lo,hi,pt=b.lo,b.hi,b.point
                    route="constrained_convex"
                else:
                    b=seek(p,box,cs,tol=tol,budget=budget)
                    if not check(p,box,cs,b,tol=tol):
                        return {"status":"unresolved","verified":False,"reason":"partition replay failed"}
                    lo,hi,pt=b.lower,b.upper,b.point
                    route="constrained_partition"
            status=b.status
            bad=False
        else:
            b=choose(p,box,parts=parts,offset=offset,tol=tol,budget=budget)
            lo,hi,pt=b.lo,b.hi,b.witness
            route=b.route
            status=b.status
            bad=b.factor_rejected
    except OverflowError:
        return {"status":"unresolved","verified":False,"reason":"exact arithmetic limit"}
    return {"status":status,"route":route,"verified":True,
            "minimum_lower":str(lo) if lo is not None else None,
            "feasible_upper":str(hi) if hi is not None else None,
            "feasible_point":[str(x) for x in pt] if pt is not None else None,
            "supplied_factorization_rejected":bad}
