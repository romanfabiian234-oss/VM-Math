"""Separate one witness, all minimizers, and stationary nonminima on a parabola."""
import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
from sympy import Poly,Rational,Symbol
from experiment_queue import atomic

def loss(x,a,b,h,k):return (x-h)**2+(a*x*x+b-k)**2
def normalized_derivative(t,a,b,h,k):return 2*a*a*t**3+(1+2*a*(b-k))*t-abs(h)
def certificate(a,b,h,k):
    assert a>0
    V=1+2*a*(b-k)
    if h==0:
        q=max(F(0),-V/(2*a*a))
        return 'one_at_axis' if q==0 else 'two_equal_global',q
    lo=F(0);hi=F(1)
    while normalized_derivative(hi,a,b,h,k)<=0:hi*=2
    for _ in range(35):
        mid=(lo+hi)/2
        if normalized_derivative(mid,a,b,h,k)>0:hi=mid
        else:lo=mid
    return 'one_off_axis',(lo,hi)

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    assert certificate(F(1),F(0),F(0),F(1))==('two_equal_global',F(1,2))
    assert certificate(F(1),F(0),F(0),F(3))==('two_equal_global',F(5,2))
    assert certificate(F(1),F(0),F(0),F(1,2))==('one_at_axis',F(0))
    X=Symbol('x')
    g=Random(618);C=Counter()
    for j in range(700):
        a=F(g.randint(1,29),g.randint(1,19));b=F(g.randint(-11,13),g.randint(1,9));k=F(g.randint(-20,25),g.randint(1,8))
        h=F(0) if j%3==0 else F(g.choice((-1,1))*g.randint(1,25),g.randint(1,17))
        kind,v=certificate(a,b,h,k);C[kind]+=1
        if h==0:
            w=1+2*a*(b-k);u=max(F(0),-w/(2*a*a))
            assert a*a*u*u+w*u<=0 and v==u
            if kind=='two_equal_global':assert u>0 and -w>0
        else:
            l,r=v
            Q=Poly(2*Rational(a*a)*X**3+Rational(1+2*a*(b-k))*X-Rational(abs(h)),X,domain='QQ')
            roots=Q.intervals(eps=Rational(1,10**9),inf=0)
            assert len(roots)==1 and roots[0][1]==1
            ((c,d),m)=roots[0];assert min(F(d),r)>=max(F(c),l)
            assert normalized_derivative(l,a,b,h,k)<=0<=normalized_derivative(r,a,b,h,k)
            assert loss(abs(h)*(1 if h>0 else -1),a,b,h,k)<loss(abs(h)*(-1 if h>0 else 1),a,b,h,k)
    for j in range(1,90):
        h=F(1,10**j)
        assert certificate(F(1),F(0),h,F(3))[0]=='one_off_axis'
    atomic(args.out,dict(route='global_nearest_parabola_branch_count',counts=C,
      proof='With positive curvature a and target horizontal coordinate h, reflection strictly improves the wrong side whenever h≠0. On the correct half-axis solve 2a²t²+1+2a(b−k)=|h|/t: the two sides are strictly increasing and decreasing respectively, giving a unique positive global minimizer. For h=0 use q=x²≥0 and minimize a convex quadratic in q; q>0 gives two distinct minimizers, q=0 gives one even when the original second derivative vanishes. Exact bisection and independent polynomial root isolation agree. Exam-style source problems list both off-axis and axial cases; no unsupported assumption that every stationary point minimizes distance.',
      sources='Sloughter Optimization §1.10 and Mission College Applied Optimization exercises.'))
if __name__=='__main__':main()
