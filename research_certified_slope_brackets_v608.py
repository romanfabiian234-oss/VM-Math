"""Fast verified interval narrowing for a convex increasing implicit root."""
import argparse
from collections import Counter
from fractions import Fraction as F
from random import Random
from statistics import median
from pathlib import Path
from experiment_queue import atomic
from research_implicit_approx_error_v607 import f,box,approximation,fixed_round

def slope(x,a,b):return x**5*(7*x-6*a)+b
def solve(a,b,lower,upper,mode,target=8):
    visits=0;steps=0;precision=10**(target+5)
    l,h=lower,upper;fl=f(l,a,b);fh=f(h,a,b);assert fl<=0<=fh
    while fixed_round(l,h,target) is None and steps<55:
        steps+=1
        if mode=='split':
            p=(l+h)/2;m=f(p,a,b);visits+=1
            if m<=0:l=p;fl=m
            else:h=p;fh=m
        else:
            # Convex graph below the secant: its intercept is lower.
            z=(l*fh-h*fl)/(fh-fl)
            # Above its tangent: the positive-side Newton intercept is upper.
            u=h-fh/slope(h,a,b)
            v,v0=F((z*precision)//1,precision),F(-((-u*precision)//1),precision)
            m,n=max(l,v),min(h,v0)
            if (m,n)==(l,h):
                m=(l+h)/2;s=f(m,a,b);visits+=1
                if s<=0:l=m;fl=s
                else:h=m;fh=s
            else:
                l,h=m,n;fl,fh=f(l,a,b),f(h,a,b);visits+=2
                assert fl<=0<=fh
    return fixed_round(l,h,target),visits,steps
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);q=p.parse_args()
    l,r,a0,a1,b0,b1=box()
    assert 42*l-30*a1>0
    g=Random(608);C=Counter();moves={'split':[],'tangent_secant':[]}
    for i in range(700):
        a=F(g.randint(990,1040),1000);b=F(g.randint(1960,2080),1000)
        _,lo,hi,_=approximation(a,b)
        X=solve(a,b,lo,hi,'split');Y=solve(a,b,lo,hi,'tangent_secant')
        assert X[0]==Y[0] and X[0] is not None
        moves['split'].append(X[1]);moves['tangent_secant'].append(Y[1])
        C['checked_8_decimal_values']+=1;C['fewer_residual_evaluations']+=Y[1]<X[1]
    atomic(q.out,dict(route='certified_convex_root_refinement',controls=C,median_residual_evaluations={k:median(v) for k,v in moves.items()},
       proof='On the preverified box the polynomial is increasing and convex. The sign-change secant crosses left of the true root; the tangent from the positive endpoint crosses right of it. Rational rounding is applied outward on a fixed fine lattice and values are checked in the original polynomial. Compare identical target precision against bisection; evaluation counts exclude derivative cost and are not CPU benchmarks.'))
if __name__=='__main__':main()
