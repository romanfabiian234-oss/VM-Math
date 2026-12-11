"""Strict inequality and minimum attainment under declared endpoint inclusion."""
import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
from sympy import Poly,Rational,Symbol
from experiment_queue import atomic
from research_exact_lipschitz_boundary_v570 import sign_root
from research_hybrid_lipschitz_gate_v571 import power_mult

def audit(c,a,b,closed_a,closed_b):
    assert a<b
    good,zeros=sign_root(c,a,b)
    if all(x==0 for x in c):return good,False,True
    if not good:return False,False,False
    if not zeros:return True,True,False
    x=Symbol('x');Q=Poly(sum(Rational(k)*x**j for j,k in enumerate(c)),x,domain='QQ')
    included=False
    for (u,v),m in Q.intervals(inf=Rational(a),sup=Rational(b)):
        if u==v and ((not closed_a and F(u)==a) or (not closed_b and F(v)==b)):continue
        included=True
    return good,not included,included
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    g=Random(624);C=Counter()
    for j in range(420):
        a=F(g.randint(-40,8),8);b=a+F(g.randint(1,34),10)
        A=g.randint(0,3);B=g.randint(0,3);I=bool(g.getrandbits(1))
        q=[F(1)]
        for k in range(A):q=power_mult(q,[-a,F(1)])
        for k in range(B):q=power_mult(q,[b,F(-1)])
        if I:q=power_mult(q,power_mult([-(a+b)/2,F(1)],[-(a+b)/2,F(1)]))
        for i,k in [(False,False),(False,True),(True,False),(True,True)]:
            want=(A>0 and i) or (B>0 and k) or I
            ok,strict,attains_zero=audit(q,a,b,i,k)
            assert ok and strict==(not want) and attains_zero==want
            assert audit([-v for v in q],a,b,i,k)==(False,False,False)
            C['endpoint_flag_cases']+=1
            C['weak_true_strict_false']+=not strict
            C['zero_supremum_not_applicable']+=not (A or B or I)
    atomic(args.out,dict(route='exact_open_endpoint_polynomial_goal_guard',checks=C,
       proof='For a continuous polynomial, weak nonnegativity on any interval with nonempty interior is equivalent to weak nonnegativity on its closure. Strict positivity additionally excludes roots on the actual declared domain, not the closure. An excluded root still fixes the zero infimum for a nonnegative polynomial, but supplies no minimizer. Exact isolating intervals and multiplicities distinguish included endpoint, excluded endpoint and interior equality.'))
if __name__=='__main__':main()
