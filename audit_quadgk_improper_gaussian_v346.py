"""Rational quadrature plus rigorous improper Gaussian tail bounds."""
import argparse,hashlib,json
from fractions import Fraction as Q
from pathlib import Path
from audit_flyspeck_elementary_box_v336 import exp0,power,mul
from audit_rocq_interval_documented_integral_v343 import PI,root,outward

BLOB="fc6f53353f53907c0101db69e50d0c03599915b8"
def add(a,b):return outward((a[0]+b[0],a[1]+b[1]))
def scalar(c,x):return outward(mul((Q(c),Q(c)),x))
def expneg(lo,hi):return outward((exp0(-hi)[0],exp0(-lo)[1]))
def analyze(m,n,T=Q(4)):
    h=T/n; lo=hi=Q(0)
    for i in range(n):
        a,b=i*h,(i+1)*h; c=(a+b)/2
        vv=scalar(c**m,expneg(c*c,c*c));f=expneg(a*a,b*b)
        # (x^m e^-x^2)'' = e^-x^2(m(m-1)x^(m-2)-(4m+2)x^m+4x^(m+2)).
        p=add(scalar(-4*m-2,power((a,b),m)),scalar(4,power((a,b),m+2)))
        if m>=2:p=add(p,scalar(m*(m-1),power((a,b),m-2)))
        d=mul(p,f)
        err=max(map(abs,d))*h**3/24
        lo+=h*vv[0]-err;hi+=h*vv[1]+err
    a=exp0(-T*T)[1]
    # x/T >= 1 on the omitted ray, followed by integration by parts.
    tail=a/(2*T)
    for k in range(2,m+1,2):
        tail=Q(1,2)*T**(k-1)*a+Q(k-1,2)*tail
    return outward((2*lo,2*(hi+tail))),2*tail
def audit(p):
    data=p.read_bytes()
    if hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()!=BLOB:raise ValueError("source identity")
    s=data.decode()
    assert "exp(-x^2), -Inf,Inf)[1] ≈ sqrt(pi)" in s and "x^4 * exp(-x^2), -Inf, Inf)[1] ≈ 3sqrt(π)/4" in s
    out=[]
    for m,coef in ((0,Q(1)),(4,Q(3,4))):
        L=coef*root(PI[0])[0];U=coef*root(PI[1])[1]
        for n in (8,16,32,64,128,256,512):
            (a,b),tail=analyze(m,n)
            ok=a>=U-Q(1,1000) and b<=L+Q(1,1000)
            if ok:
                assert analyze(m,n)==((a,b),tail)
                break
        out.append(dict(verified=ok,positive_half_boxes=n,rigorous_combined_tail_max=float(tail),width=float(b-a)))
    return dict(git_blob=BLOB,authored_integrals=2,verified=sum(x["verified"] for x in out),
       centered_tail_diagnostics=out,absolute_tolerance="1/1000",fit_admitted=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--threads",type=int,required=True)
    a=p.parse_args();assert a.threads==1
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
