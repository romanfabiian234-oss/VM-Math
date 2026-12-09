"""Exact ideal-integrand diagnostics; no Boost code is executed."""
import argparse
import hashlib
import json
import time
from fractions import Fraction as Q
from pathlib import Path

from audit_rocq_interval_documented_integral_v343 import PI, outward
from audit_rocq_interval_quadrature_remainder_v344 import con, jadd, jinv, jmul

BLOB = "ffd55352b15e24483d574e1cac3381c6a304300b"
EPS = Q(1, 10**6)
CAP = 1024
JET_ZERO = con(0)
JET_ONE = con(1), JET_ZERO, JET_ZERO


def const(x):
    return con(x), JET_ZERO, JET_ZERO


def quarter_circle_jet(x):
    # x(original)=2t/(1+t²), sqrt(1-x²)=(1-t²)/(1+t²)
    # on 0<=t<=1, and dx/dt=2(1-t²)/(1+t²)^2.
    t = x, con(1), JET_ZERO
    z = jmul(t,t)
    numerator = jadd(JET_ONE, jmul(const(-1),z))
    inverse = jinv(jadd(JET_ONE,z))
    v = jmul(numerator,inverse)
    return jmul(const(2), jmul(jmul(v,v),inverse))


def quarter_circle(n):
    h = Q(1,n)
    lo = hi = Q(0)
    for i in range(n):
        a,b = i*h,(i+1)*h
        t = (a+b)/2
        v = 2*(1-t*t)**2/(1+t*t)**3
        d2 = quarter_circle_jet((a,b))[2]
        err = max(map(abs,d2))*h**3/24
        lo += h*v-err
        hi += h*v+err
    return outward((lo,hi))


def double_log(n):
    # On (0,1), expand -log(1-x) into positive powers; monotone
    # convergence gives integral sum 1/[k(k+1)^2], k>=1,
    # since integration by parts gives integral x^k*(-log x)=1/(k+1)^2.
    # For k>n terms are < 1/k^3, sum <= integral_n^infinity t^-3.
    s = sum((Q(1,k*(k+1)**2) for k in range(1,n+1)),Q(0))
    return outward((s,s+Q(1,2*n*n)))


def verify(certificate,target):
    return certificate[0] >= target[1]-EPS and certificate[1] <= target[0]+EPS


def check_source(path):
    b = path.read_bytes()
    if hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()!=BLOB:
        raise ValueError("not the pinned source blob")
    return b.decode()


def audit(path):
    s = check_source(path)
    a,b = (s.index(x) for x in ("void test_singular()", "void test_ca()"))
    singular = s[a:b]
    assert all(x in singular for x in ("log(x)*log(1-x)", "integrate(f, (Real) 0, (Real) 1", "2 - pi<Real>()*pi<Real>()*half<Real>()*third<Real>()"))
    c = s.index("return sqrt(1 - t*t);",s.index("void test_three_quadrature_schemes_examples()"))
    assert "integrate(f6, (Real) 0 , (Real) 1)" in s[c:c+200] and "Q_expected = pi<Real>()/4;" in s[c:c+200]
    assert quarter_circle_jet(con(0))[2] == con(-20)
    assert quarter_circle_jet(con(1))[0] == con(0)
    assert double_log(1) == (Q(1,4),Q(3,4))
    cases = {
        "two_sided_log":(double_log,(2-PI[1]**2/6,2-PI[0]**2/6),"log undefined at both ends"),
        "quarter_circle":(quarter_circle,(PI[0]/4,PI[1]/4),"unbounded first derivative at right endpoint"),
    }
    out={}
    for label,(cert,target,reason) in cases.items():
        t=time.process_time_ns()
        for n in (8,16,32,64,128,256,512,CAP):
            z=cert(n)
            ok=verify(z,target)
            if ok:
                break
        out[label]=dict(verified=ok, first_passing_terms_or_cells=n if ok else None,
                        max_terms_or_cells=CAP, certificate_width=float(z[1]-z[0]),
                        search_cpu_ms=(time.process_time_ns()-t)/1e6, direct_abstention=reason)
    return dict(git_blob=BLOB,absolute_tolerance=str(EPS),authored_cases=len(out),
                verified=sum(x["verified"] for x in out.values()),diagnostics=out,fit_admitted=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,required=True)
    a=p.parse_args()
    assert a.threads==1
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
