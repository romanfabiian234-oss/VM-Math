"""Matched exact midpoint+tail policies on one source family of log moments."""
import argparse
import json
import time
from fractions import Fraction as Q
from functools import lru_cache
from math import factorial
from pathlib import Path

from audit_boost_endpoint_certificates_v347 import BLOB, check_source
from audit_flyspeck_elementary_box_v336 import LOG2, exp0, log0, power
from audit_rocq_interval_documented_integral_v343 import outward
from audit_rocq_interval_quadrature_remainder_v344 import con, plus, times

CUT = Q(1,2**16)
T = times(con(16),LOG2)
EPS = Q(1,10000)
CAP = 512


def scale(x,p):
    return times(con(x),p)


def powi(v,n):
    return outward(power(v,n))


def xp(v,n):
    if n < 0:
        return v[1]**n,v[0]**n
    return powi(v,n)


@lru_cache(maxsize=8192)
def log_neg(x):
    a,b = log0(x)
    return outward((-b,-a))


@lru_cache(maxsize=8192)
def exp_neg(l,u):
    # Split the argument into four equal parts before using the local Taylor enclosure.
    return powi(outward((exp0(-u/4)[0],exp0(-l/4)[1])),4)


def polynomial(z,n,a,b,c):
    total = scale(a,powi(z,n))
    if n >= 1:
        total = plus(total,scale(b,powi(z,n-1)))
    if n >= 2:
        total = plus(total,scale(c,powi(z,n-2)))
    return total


def tail(p,n):
    # Both methods omit x in (0,CUT); under x=exp(-t),
    # repeated integration by parts gives the closed positive polynomial below.
    q = p+1
    return scale(CUT**q, sum_interval(
        scale(Q(factorial(n),factorial(k)*q**(n-k+1)),powi(T,k)) for k in range(n+1)))


def sum_interval(terms):
    result=con(0)
    for v in terms:
        result=plus(result,v)
    return result


def enclosure(mode,p,n,N):
    I = tail(p,n)
    q = p+1
    if mode=="geometric_x":
        # Sixteen dyadic shells, so the direct policy is also endpoint-aware.
        assert N%16==0
        div = N//16
        grids = ((Q(1,2**k),Q(1,2**(k-1)),div) for k in range(16,0,-1))
    else:
        # t=T*u, u in [0,1]. Integrand is T^(n+1)*u^n*exp(-q*T*u).
        grids = ((Q(0),Q(1),N),)
        Tn = powi(T,n+1)
        H = scale(q,T)
    lo,hi=I
    for l,u,count in grids:
        h=(u-l)/count
        for i in range(count):
            a,b=l+i*h,l+(i+1)*h
            m=(a+b)/2
            if mode=="geometric_x":
                log = log_neg(b)[0],log_neg(a)[1]
                mid = times(con(m**p),powi(log_neg(m),n))
                d2 = times(xp((a,b),p-2),polynomial(log,n,p*(p-1),-n*(2*p-1),n*(n-1)))
            else:
                mid = times(times(Tn,con(m**n)),exp_neg(*times(H,con(m))))
                z=(a,b)
                coef = times(powi(H,2),powi(z,n))
                if n>=1:
                    coef=plus(coef,scale(-2*n,times(H,powi(z,n-1))))
                if n>=2:
                    coef=plus(coef,scale(n*(n-1),powi(z,n-2)))
                d2=times(times(Tn,exp_neg(*times(H,z))),coef)
            e=max(map(abs,d2))*h**3/24
            lo += h*mid[0]-e
            hi += h*mid[1]+e
    return outward((lo,hi))


def audit(path):
    src=check_source(path)
    k=src.index("CRC Section 5.5, integral 585:")
    block=src[k:k+800]
    assert all(x in block for x in ("n < 3", "m < 3", "pow(x, Real(m))*pow(log(1/x), Real(n))", "integrate(f, (Real) 0, (Real) 1", "tgamma(np1)/pow(mp1, np1)"))
    kz=src.index("// CRC Definite integral 585")
    assert all(x in src[kz:kz+500] for x in ("x*x*t*t*t", "t = log(1/x)", "(Real) 2/ (Real) 27"))
    assert LOG2[0]>0 and tail(0,0)[0]<=CUT<=tail(0,0)[1]
    cases=[]
    for p,n in [(m,k) for k in (1,2) for m in range(3)]+[(2,3)]:
        g=Q(factorial(n),(p+1)**(n+1))
        row={"m":p,"n":n,"target":str(g)}
        for mode in ("geometric_x","log_substitution"):
            log_neg.cache_clear(); exp_neg.cache_clear()
            t=time.process_time_ns()
            for N in (16,32,64,128,256,CAP):
                l,u=enclosure(mode,p,n,N)
                # Stricter than tolerance: actual exact authored value must also be in the enclosure.
                assert l<=g<=u,(p,n,mode,N)
                ok=l>=g-EPS and u<=g+EPS
                if ok:
                    break
            row[mode]=dict(passes=ok,first_passing_cells=N if ok else None,
                           width=float(u-l),search_cpu_ms=(time.process_time_ns()-t)/1e6)
        cases.append(row)
    return dict(git_blob=BLOB,max_cells=CAP,single_attribution_family=True,cases=cases,
                verified={m:sum(x[m]["passes"] for x in cases) for m in ("geometric_x","log_substitution")},
                tolerance=str(EPS),polynomial_controls_excluded=3,fit_admitted=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,required=True)
    a=p.parse_args()
    assert a.threads==1
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
