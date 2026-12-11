"""Quantitative IFT: explicitly distinguish a stronger certificate from an obstruction."""
import argparse
from fractions import Fraction as F
from decimal import Decimal,localcontext
from collections import Counter
from random import Random
from pathlib import Path
from experiment_queue import atomic

def cert(s,t):return (1+t*t)*s*s+t*s<F(3,4)
def obstruct(s,t):return s*s+2*t*s>1
def q(x):return Decimal(x.numerator)/Decimal(x.denominator)
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    g=Random(594);C=Counter();rat=[]
    with localcontext() as ctx:
        ctx.prec=85
        for i in range(1400):
            t=F(g.randint(0,350),g.randint(1,65));T=q(t)
            D=Decimal('1.5')/((4*T*T+3).sqrt()+T)
            U=1/((1+T*T).sqrt()+T)
            assert D<U and Decimal(3).sqrt()/2-Decimal('1e-70')<=D/U
            # Normalize b/a=1. The stronger disk certificate lies above the
            # rational rectangle certificate measured in V593.
            rect=1/(2*(1+t));assert cert(rect,t)
            for lo in [F(D)*F(1,2),F(D)*F(9,10),F(D)*F(999,1000)]:
                assert cert(lo,t) and not obstruct(lo,t)
                C['verified_inner_scopes']+=1
            for hi in [F(U)*F(5,4),F(U)*F(1001,1000)]:
                assert obstruct(hi,t) and not cert(hi,t)
                # For extremal quadratic -t*x+y-(x²+y²)/2 the largest
                # possible value over all y occurs at y=1, and is negative.
                assert -t*hi+F(1,2)-hi*hi/2<0
                C['verified_outer_obstructions']+=1
            rat.append(float(D/U))
    atomic(a.out,dict(route='quantitative_ift_sufficient_vs_obstruction',checks=C,observed_ratios=dict(min=min(rat),max=max(rat)),
       proof='Write t=c/b and s=ar/b. For the rectangular bracket take normalized height sqrt(1−s²). Its corner norm is b/a and F_y is positive strictly inside. A strict opposite-sign Taylor bracket is guaranteed if sqrt(1−s²)>t*s+1/2, equivalently (1+t²)s²+t*s<3/4. Its positive radius limit is 3/[2(sqrt(4t²+3)+t)]. Conversely the exact smooth quadratic F(x,y)=−c*x+b*y−a(x²+y²)/2 has no root beyond normalized radius U=sqrt(t²+1)−t. The lower/upper ratio is at least sqrt(3)/2: substitute s=(sqrt(3)/2)*U and tU=(1−U²)/2 into the lower criterion. The gap is genuinely unproved by these certificates, not evidence of optimality. At c=0 the disk/bracket lower radius matches its own limit; do not conflate it with the global bound.'))
if __name__=='__main__':main()
