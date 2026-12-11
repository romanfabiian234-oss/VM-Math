"""Retain the sharp bound while distinguishing removal of an actual optimizer."""
import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
from sympy import Poly,Rational
from experiment_queue import atomic
from research_rational_inequality_domain_v625 import X,atroots,coeff
from research_exact_lipschitz_boundary_v570 import sign_root

def extrema(P,Q,a,b,ca,cb):
    if Q.is_zero:return 'empty_domain',None
    assert a<b
    f,r=P.div(Q)
    if not r.is_zero:return 'unsupported_nonpolynomial_core',None
    d=f.diff();curv=d.diff()
    if curv.is_zero or not sign_root(coeff(curv),a,b)[0]:return 'not_strictly_convex_certificate',None
    A,B=Rational(a),Rational(b)
    l=ca and Q.eval(A)!=0;r=cb and Q.eval(B)!=0
    if d.eval(A)>=0:minatt=l;kind='left'
    elif d.eval(B)<=0:minatt=r;kind='right'
    else:
        # There is only one derivative root in the interior by the strict
        # monotonicity certificate. It is excluded only if the original Q vanishes.
        minatt=not atroots(Q.gcd(d),a,b,False,False)
        kind='interior'
    h=max(f.eval(A),f.eval(B))
    maxatt=(f.eval(A)==h and l) or (f.eval(B)==h and r)
    return 'checked',dict(min_attained=bool(minatt),max_attained=bool(maxatt),min_location=kind,max_value=str(h))

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    a,b=F(-1),F(1);g=Random(626);C=Counter()
    for _ in range(440):
        t=F(g.randrange(-8,9),4)
        eps=Rational(g.randint(0,15),9)
        f=Poly((X-Rational(t))**2+eps*(X-Rational(t))**4+g.randint(-3,8),X,domain='QQ')
        lo,hi=g.choice((True,False)),g.choice((True,False))
        holes=g.sample(list(dict.fromkeys([a,b,t,F(-1,3),F(2,3)])),g.randint(0,3))
        Q=Poly(1,X,domain='QQ')
        for h in holes:Q*=Poly(X-Rational(h),X,domain='QQ')**g.randint(1,3)
        precise=max(a,min(b,t))
        def admitted(x):return x not in holes and (x!=a or lo) and (x!=b or hi)
        want=admitted(precise)
        status,z=extrema(f*Q,Q,a,b,lo,hi)
        assert status=='checked' and z['min_attained']==want
        m=max(f.eval(a),f.eval(b))
        assert z['max_attained']==any(f.eval(x)==m and admitted(x) for x in (a,b))
        C['verified_profiles']+=1
        C['minimum_not_attained']+=not z['min_attained']
        C['maximum_not_attained']+=not z['max_attained']
    atomic(args.out,dict(route='convex_extension_extrema_attainment',checks=C,
       proof='On a nondegenerate interval, a rational expression whose reduced core is a polynomial agrees densely with that continuous extension. Its infimum and supremum are unchanged by finitely many original holes or open endpoints, but a minimum/maximum requires an admissible optimizer. An exact strictly convex certificate gives one closure minimizer; the original denominator and derivative gcd detect loss of an interior minimizer without approximating its algebraic coordinates. Endpoint maxima are checked separately, retaining ties. Cases without polynomial core or proven strict convexity are unsupported.'))
if __name__=='__main__':main()
