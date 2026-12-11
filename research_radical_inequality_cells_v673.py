"""Certify exact radical order regions, without unrestricted squaring."""
import argparse
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
import random
from experiment_queue import atomic
from research_rational_sign_cells_v672 import canonical, includes, probes, required


def guarded(a,b,p,op):
    if a<0:
        return False
    # p is A-B². When B<0 the root is greater regardless of p.
    c=1 if b<0 else (p>0)-(p<0)
    return required(c,op)


def oracle(a,b):
    if a<0:
        return None
    sn,sd=isqrt(a.numerator),isqrt(a.denominator)
    if sn*sn==a.numerator and sd*sd==a.denominator:
        sq=F(sn,sd)
        return (sq>b)-(sq<b)
    # Enclose irrational sqrt(A) by dyadic intervals, not an unguarded square.
    for k in range(0,128,4):
        n=isqrt((a.numerator << (2*k))//a.denominator)
        lo,hi=F(n,1<<k),F(n+1,1<<k)
        if lo>=b:
            return 1
        if hi<=b:
            return -1
    raise ArithmeticError('precision not certified')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True)
    cfg=p.parse_args()
    rng=random.Random(673)
    exact=unguarded_wrong=bad_fixtures=irrational_check=0
    for _ in range(1700):
        r,s,t=(F(rng.randrange(-6,7),rng.randrange(1,7)) for i in range(3))
        flip=rng.choice((-1,1))
        hole=F(rng.randrange(-6,7),rng.randrange(1,7))
        op=rng.choice(('gt','ge','lt','le','eq'))
        slope,constant=2*t-r-s,r*s-t*t
        points={r,s,t,hole}
        if slope:
            points.add(-constant/slope)
        bp=sorted(points)
        checks=probes(bp)
        picked=[]; truth=[]; mut=[]
        for x in checks:
            av=(x-r)*(x-s); bv=flip*(x-t); pv=slope*x+constant
            got=guarded(av,bv,pv,op) and x!=hole
            sign=oracle(av,bv)
            want=sign is not None and required(sign,op) and x!=hole
            picked.append(got);truth.append(want)
            mut.append(av>=0 and x!=hole and required(pv,op))
            irrational_check+=av>=0 and (isqrt(av.numerator)**2!=av.numerator or isqrt(av.denominator)**2!=av.denominator)
        encoded=canonical(bp,picked)
        assert picked==truth==[includes(encoded,x) for x in checks]
        exact+=len(checks)
        bad_fixtures+=mut!=truth
        unguarded_wrong+=sum(x!=y for x,y in zip(mut,truth))
    # Same squared inequality: sqrt(x²) <= x differs from sqrt(x²) <= -x.
    assert guarded(F(1),F(1),F(0),'le') and not guarded(F(1),F(-1),F(0),'le')
    atomic(cfg.out,dict(route='radical_inequality_sign_partition',fixtures=1700,
        exact_cell_probes=exact,irrational_enclosures=irrational_check,
        unguarded_wrong_cells=unguarded_wrong,unguarded_wrong_fixtures=bad_fixtures))


if __name__=='__main__':
    main()
