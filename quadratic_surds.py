"""Exact real roots of bounded quadratic equations, including verified surds."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
import math
from pathlib import Path
import random
import resource
import time

from expression_eval import Unsupported
from polynomial_scope import compile_scope,solve as rational_only


def separate_square(q):
    num,den=q.numerator,q.denominator
    n=num*den
    if not 1<=n<=2_000_000:
        raise Unsupported("radical_reduction_budget")
    square=1
    d=2
    while d*d<=n:
        factor=d*d
        while n%factor==0:
            n//=factor
            square*=d
        d+=1
    return Q(square,den),n


def quadratic(q,allow_unreduced=False):
    p,var,_,_,_=compile_scope(q,2)
    if var is not None or len(p)!=3:
        raise Unsupported("not_quadratic_equation")
    c,b,a=p
    disc=b*b-4*a*c
    # These constants form an explicit sign certificate for "no real roots."
    if disc<0:
        return "no_real",()
    u=-b/(2*a)
    if disc==0:
        if a*u*u+b*u+c or 2*a*u+b:
            raise RuntimeError("double-root certificate")
        return "rational",((u,2),)
    try:
        k,d=separate_square(disc)
    except Unsupported as e:
        if not allow_unreduced or str(e)!="radical_reduction_budget":
            raise
        num=math.isqrt(disc.numerator)
        den=math.isqrt(disc.denominator)
        if num*num==disc.numerator and den*den==disc.denominator:
            k,d=Q(num,den),1
        else:
            k,d=Q(1),disc
    v=k/abs(2*a)
    if 2*u!=-b/a or u*u-v*v*d!=c/a:
        raise RuntimeError("Vieta certificate")
    if a*(u*u+v*v*d)+b*u+c or (2*a*u+b)*v:
        raise RuntimeError("surd substitution certificate")
    if d==1:
        return "rational",((u-v,1),(u+v,1))
    return "conjugate",(u,v,d)


def render(q):
    return f"({q.numerator}/{q.denominator})"


def examples(seed,n):
    r=random.Random(seed)
    for _ in range(n):
        mid=Q(r.randint(-20,20),r.randint(1,4))
        width=Q(r.randint(1,7),r.randint(1,4))
        d=r.choice((2,3,5,7,11,13))
        a=r.choice((1,2,3,-1,-2))
        t=f"{a}*(x-{render(mid)})**2"
        z=a*width*width*d
        yield "irrational",f"Solve {t} = {render(z)}.",("conjugate",(mid,width,d))
        yield "no_real",f"Solve {t} = {render(-z)}.",("no_real",())
        yield "rational",f"Solve {t} = {render(a*width*width)}.",("rational",((mid-width,1),(mid+width,1)))
        yield "double",f"Solve {t} = 0.",("rational",((mid,2),))
        yield "outside_degree","Solve x**3 - 7 = 0.",None


def run():
    start=time.process_time()
    result={}
    for name,q,expected in examples(101533,72):
        counts=result.setdefault(name,{"new":Counter(),"rational_only":Counter()})
        for mode,c in counts.items():
            c["n"]+=1
            try:
                got=quadratic(q) if mode=="new" else ("rational",rational_only(q,2)[1])
            except (Unsupported,ArithmeticError):
                c["correct_refusal" if expected is None else "refused"]+=1
                continue
            c["right" if expected==got else "unexpected_answer" if expected is None else "wrong"]+=1
    return {"panels":result,"seed":101533,"cpu_s":time.process_time()-start,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(),indent=2,sort_keys=True)+"\n")
