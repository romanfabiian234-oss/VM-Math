"""Uniform continuity across rational-function interval domains with exact guards."""
import argparse
from collections import Counter
from fractions import Fraction as F
from random import Random
from pathlib import Path
from sympy import Poly,Rational,Symbol
from experiment_queue import atomic
from research_exact_polynomial_modulus_v569 import trim,evalp
from research_hybrid_lipschitz_gate_v571 import power_mult

def z(c):
    x=Symbol('x');return Poly(sum(Rational(t)*x**i for i,t in enumerate(trim(c))),x,domain='QQ')
def classify(P,Q,a,b,closed_a,closed_b):
    assert a is None or b is None or a<b
    assert (not closed_a or a is not None) and (not closed_b or b is not None)
    p,q=z(P),z(Q)
    if q.is_zero:return 'undefined'
    roots=q.intervals(inf=None if a is None else Rational(a),sup=None if b is None else Rational(b))
    for (u,v),m in roots:
        if u==v and (a is not None and F(u)==a and not closed_a or b is not None and F(v)==b and not closed_b):
            continue
        return 'undefined'
    g=p.gcd(q); P=p.exquo(g);Q=q.exquo(g)
    if any(C is not None and Q.eval(Rational(C))==0 for C in (a,b)):
        return 'finite_endpoint_pole'
    if not P.is_zero and (a is None or b is None) and P.degree()-Q.degree()>1:
        return 'superlinear_tail'
    return 'uniform_and_lipschitz'

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    H=F(0);J=F(1)
    R=[
       ([1],[0,1],H,J,False,True,'finite_endpoint_pole'),
       ([0,1],[0,1],H,J,False,True,'uniform_and_lipschitz'),
       ([0,1],[0,1],H,J,True,True,'undefined'),
       ([1],[0,1],F(-1),J,False,False,'undefined'),
       ([0,0,1],[1],H,None,False,False,'superlinear_tail'),
       ([1,0,1],[1,1],H,None,False,False,'uniform_and_lipschitz'),
       ([1],[1,0,1],None,None,False,False,'uniform_and_lipschitz'),
       ([0,0,1],[1],H,J,False,False,'uniform_and_lipschitz'),
       ([0],[0],H,J,False,False,'undefined')]
    for *q,exp in R:assert classify(*q)==exp
    g=Random(574);C=Counter()
    for j in range(520):
        u=F(g.randint(-7,7),3);v=u+1
        w=F(g.randint(-6,6),4);Q=power_mult([w,1],[w,1]);Q[0]+=1
        d=g.randint(0,5);P=[F(g.randint(-5,5),3) for k in range(d)]+[F(1)]
        target='superlinear_tail' if d>3 else 'uniform_and_lipschitz'
        for a0,b0,ca,cb in [(u,None,False,False),(None,v,False,True),(None,None,False,False)]:
            assert classify(P,Q,a0,b0,ca,cb)==target;C['exact_tail_cases']+=1
        Q2=power_mult(Q,[-u,1])
        assert classify([1],Q2,u,v,False,True)=='finite_endpoint_pole'
        assert classify([1],Q2,u,v,True,True)=='undefined'
        assert classify([-u,1],Q2,u,v,False,True)=='uniform_and_lipschitz'
        assert classify([-u,1],Q2,u,v,True,True)=='undefined'
        assert classify([-u,1],Q2,u-1,v,False,True)=='undefined'
        C['changes_only_endpoint_domain']+=5
    atomic(a.out,dict(route='exact_uniform_rational_scope',controls=C,explicit_examples=len(R),
       proof='On the declared interval first check original zeros (even where removable). At an excluded finite endpoint a reduced genuine pole is unbounded locally, contradicting uniform continuity on that bounded subinterval. Otherwise the reduced derivative is continuous near finite endpoints. At infinity quotient by polynomial division has bounded derivative precisely when polynomial part has degree at most one; otherwise take points x and x+h(x) with h proportional to |x|^(1-d) to give a nonvanishing difference along the unbounded tail. In the remaining cases the derivative is bounded globally, hence Lipschitz. Only rational functions on one nondegenerate real interval, not arbitrary rational subdomains or all continuous functions.'))
if __name__=='__main__':main()
