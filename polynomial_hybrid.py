"""Offer roots or factorization with independently checked rational certificates."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import re
import resource
import time

from expression_eval import Unsupported, execute, parse
from linear_external import sample
from polynomial_verified import DEGREE, add, convert, divided, envelope, horner, mul, rational_roots


def verify_certificate(p, scale, factors):
    if len(p)<2 or not scale or scale!=p[-1]:
        raise Unsupported("bad_scale_or_domain")
    roots=[x for x,m in factors]
    if (len(roots)!=len(set(roots)) or not all(isinstance(x,Q) for x in roots)
        or any(type(m) is not int or not 1<=m<=DEGREE for _,m in factors)
        or sum(m for _,m in factors)!=len(p)-1):
        raise Unsupported("bad_multiplicity")
    out=[scale]
    for root,m in factors:
        for _ in range(m):
            out=mul(out,[-root,Q(1)])
    if out!=p:
        raise Unsupported("failed_factor_certificate")
    return tuple(sorted(factors))


def from_own(p):
    rest=p.copy()
    factors=[]
    for x in rational_roots(p):
        count=0
        while len(rest)>1 and horner(rest,x)==0:
            rest=divided(rest,x)
            count+=1
        factors.append((x,count))
    if len(rest)!=1:
        raise Unsupported("incomplete_rational_certificate")
    return rest[0],verify_certificate(p,rest[0],factors)


def from_sympy(p):
    import sympy as s
    if len(p)<2:
        raise Unsupported("not_nonconstant")
    x=s.Symbol("x")
    pol=s.Poly.from_list([s.Rational(q.numerator,q.denominator) for q in reversed(p)],x,domain=s.QQ)
    d=pol.ground_roots()
    cert=[(Q(int(q.p),int(q.q)),int(m)) for q,m in d.items()]
    return p[-1],verify_certificate(p,p[-1],cert)


def solve(q,fallback):
    l=r=None
    if q.startswith("Factor ") and q.endswith(".") and len(q)<300:
        text=q[7:-1]
        names=set(re.findall("[A-Za-z]",text))
        if len(names)!=1:
            raise Unsupported("factor_variable")
        v=next(iter(names))
        p=convert(parse(text,variable=v))
    else:
        l,r=envelope(q)
        p=add(convert(l),convert(r),-1)
        v=None
    used=False
    try:
        scale,factors=from_own(p)
    except Unsupported as err:
        if not fallback or str(err)!="factor_search_budget":
            raise
        scale,factors=from_sympy(p)
        used=True
    if l is not None and any(execute(l,Q,substitute=x)!=execute(r,Q,substitute=x) for x,_ in factors):
        raise RuntimeError("substitution certificate")
    return scale,factors,v,used,p


def run():
    start=time.process_time()
    report={}
    for module,seed,n in (("polynomial_roots",51103,240),("polynomial_roots_composed",11819,120)):
        rows,source=sample(seed,n,module)
        metrics={}
        time_s=Counter()
        for fallback in (False,True):
            method="hybrid" if fallback else "native"
            counts={k:Counter() for k in ("root","factor")}
            for q,g in rows:
                kind="factor" if q.startswith("Factor ") else "root"
                count=counts[kind]
                count["total"]+=1
                begin=time.perf_counter()
                try:
                    scale,cert,var,used,p=solve(q,fallback)
                    count["fallback_used"]+=int(used)
                    right=(convert(parse(g,variable=var))==p if var is not None
                           else [x for x,_ in cert]==sorted({Q(x.strip()) for x in g.split(",")}))
                    count["right" if right else "wrong"]+=1
                except (Unsupported,ValueError,ArithmeticError) as e:
                    count["refused"]+=1
                    count["reason_"+(str(e) if isinstance(e,Unsupported) else type(e).__name__)]+=1
                time_s[method]+=time.perf_counter()-begin
            metrics[method]=counts
        report[module]={"source":source,"metrics":metrics,"wall_s":time_s}
    return {"modules":report,"cpu_s":time.process_time()-start,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(),sort_keys=True,indent=2)+"\n")
