"""Exact-domain, improper and principal-value distinctions in GNU GSL source."""
import argparse
import hashlib
import json
import re
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path

from audit_flyspeck_elementary_box_v336 import log0
from audit_rocq_interval_documented_integral_v343 import PI
from audit_rocq_interval_quadrature_remainder_v344 import con, plus, times

FILES={"test.c":"b4ffea1415fe9b2daaeba27a0973ade93dceaeacf488fabac3f983d5e2e77c5f",
       "tests.c":"958d3682c31a94a47735b1282acd23a0c8e41ddc34f4a2f83d10756b29adda44"}


def logsig(n):
    """Prime factor exponents for the integer log arguments in this audit."""
    assert n>=1
    acc=Counter()
    for p in range(2,n+1):
        while not n%p:
            acc[p]+=1
            n//=p
        if n==1:
            break
    return acc


def antiderivative(z,c):
    # Integral z log|z-c|. At t=z-c=0, t*log|t| and t²*log|t| tend to 0.
    t=z-c
    return Q(-t*t,4)-c*t, {p:Q(t*t+2*c*t,2)*k for p,k in logsig(abs(t)).items()} if t else {}


def f454():
    # x=√z leaves x³ dx=z dz/2. Split explicitly at z=1,2.
    qs=Q(0)
    logs=Counter()
    for a,b in ((0,1),(1,2),(2,9)):
        for c in (1,2):
            for t,sign in ((a,-1),(b,1)):
                k,m=antiderivative(t,c)
                qs+=sign*k/2
                for p,v in m.items():
                    logs[p]+=sign*v/2
    assert qs==-27 and logs=={2:Q(61),7:Q(77,4)}
    v=con(qs)
    for p,k in logs.items():
        v=plus(v,times(con(k),log0(Q(p))))
    # For x>=2 each factor >=2, so the wrongly annotated infinite interval diverges.
    assert (2**2-1)*(2**2-2)>=4
    return v


def f455():
    # y=10x and inversion y->1/y on the upper ray cancel the ln(y) term.
    # Both log-weighted pieces are absolutely integrable: |log(y)| at 0
    # and log(y)/y² at infinity have finite integral.
    # Remaining mass of 1/(1+y²) on [0,infty) is π/2.
    return times(con(Q(-1,20)),times(PI,log0(Q(10))))


def f459():
    # Subtract exactly 1/(6x); resulting -5x²/[6(5x³+6)] is continuous.
    # Denominator >= 1 on [-1,5]. PV(1/(6x))=log(5)/6; ordinary
    # one-sided integrals diverge separately because the remainders are bounded.
    assert 5*(-1)**3+6==1 and 5*5**3+6==631
    for x in (-1,Q(-1,2),Q(1,3),2,5):
        assert 1/(6*Q(x))-Q(5*x*x,6*(5*x**3+6))==Q(1,x*(5*x**3+6))
    return times(con(Q(1,18)),log0(Q(125,631)))


def pick_reference(s,label):
    k=s.index("make_function(&"+label)
    return Q(re.findall(r"double exp_result\s*=\s*([+\-\d.Ee]+)",s[:k])[-1]),s[k:k+850]


def audit(directory):
    data={}
    for name,sha in FILES.items():
        b=(directory/name).read_bytes()
        if hashlib.sha256(b).hexdigest()!=sha:
            raise ValueError(f"source identity: {name}")
        data[name]=b.decode()
    s,t=data["test.c"],data["tests.c"]
    r1,b1=pick_reference(s,"f454")
    r2,b2=pick_reference(s,"f455")
    r3,b3=pick_reference(s,"f459")
    assert all(k in b1 for k in ("pts[0] = 0.0","pts[1] = 1.0","pts[2] = sqrt(2.0)","pts[3] = 3.0","gsl_integration_qagp"))
    assert "gsl_integration_qagiu (&fc, 0.0" in b2 and "gsl_integration_qawc (&fc, -1.0, 5.0, 0.0" in b3
    assert all(k in t for k in ("integ(f454,x,0,inf)", "61 log(2) + (77/4) log(7) - 27",
                                "integ(f455,x,0,inf) = -log(10)/20",
                                "integ(f459/(x-0),x,-1,5) = log(125/631)/18"))
    cs=[]
    for label,v,ref,classification in (
        ("f454",f454(),r1,"two interior integrable logarithmic singularities; divergence if extended to infinity"),
        ("f455",f455(),r2,"absolutely convergent; source formula comment missing pi"),
        ("f459",f459(),r3,"principal value only; both ordinary one-sided integrals diverge"),
    ):
        # Numerical regressions are secondary evidence and not the exact gold.
        diff=max(abs(x-ref) for x in v)
        cs.append(dict(id=label,scope=classification,regression_reference_within_1e6=diff<=Q(1,10**6),
                       max_difference_from_regression_value=float(diff), exact_enclosure=[str(x) for x in v],
                       decimal_enclosure=[float(x) for x in v]))
    assert cs[1]["decimal_enclosure"][0]<-0.3
    return dict(source_sha256=FILES, verified_semantic_cases=len(cs), source_comment_discrepancies=2,
                direct_closed_grid_certificates=0, results=cs, fit_admitted=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,required=True)
    a=p.parse_args()
    assert a.threads==1
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
