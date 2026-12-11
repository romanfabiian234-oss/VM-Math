"""Decide exact Lipschitz equality and distinguish derivative from secant strictness."""
import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
from sympy import Poly,Symbol,Rational
from experiment_queue import atomic
from research_exact_polynomial_modulus_v569 import trim,evalp,bound

def sign_root(c,a,b):
    c=trim(c)
    if c==[0]:return True,True
    x=Symbol('x');P=Poly(sum(Rational(f)*x**k for k,f in enumerate(c)),x,domain='QQ')
    roots=P.intervals(inf=Rational(a),sup=Rational(b))
    haszero=bool(roots)
    # A root of odd multiplicity strictly inside (a,b) has opposite signs.
    odd_inside=any(rep%2 and not (u==v and F(u) in (a,b)) for (u,v),rep in roots)
    # At most degree many sample evaluations can hit roots; choose degree+1 interior points.
    y=next(evalp(c,a+(b-a)*F(i,len(c)+1)) for i in range(1,len(c)+1) if evalp(c,a+(b-a)*F(i,len(c)+1))!=0)
    nonnegative=y>0 and not odd_inside
    return nonnegative,haszero

def classify(d,a,b,K):
    assert a<b and K>=0;d=trim(d)
    p=[-x for x in d];p[0]+=K
    q=list(d);q[0]+=K
    pp,z1=sign_root(p,a,b);qq,z2=sign_root(q,a,b)
    ok=pp and qq
    return dict(weak_lipschitz=ok,strict_derivative=ok and not(z1 or z2),
                strict_secant=ok and not(len(d)==1 and abs(d[0])==K))
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    # p' = 5 - (x²-2)²; at sqrt(2), derivative saturates but all distinct secants are strict.
    t=[1,0,4,0,-1];A=F(1);B=F(2)
    assert classify(t,A,B,5)==dict(weak_lipschitz=True,strict_derivative=False,strict_secant=True)
    assert classify([5],A,B,5)==dict(weak_lipschitz=True,strict_derivative=False,strict_secant=False)
    assert classify([0],A,B,0)==dict(weak_lipschitz=True,strict_derivative=False,strict_secant=False)
    assert not classify(t,A,B,F(49999,10000))['weak_lipschitz']
    g=Random(570);C=Counter()
    for i in range(340):
        A=F(g.randint(-4,2),3);B=A+F(g.randint(1,9),4)
        d=trim([F(g.randint(-9,9),4) for _ in range(g.randint(1,8))])
        low,hi,_,_=bound(d,A,B,F(1,16384))
        assert classify(d,A,B,hi)['weak_lipschitz']
        if hi>0 and low>F(1,160):
            assert not classify(d,A,B,low-F(1,160))['weak_lipschitz'];C['infeasible_below_point_witness']+=1
        for d0,k in [(d,hi),(d,hi+1),(d,0)]:
            T=classify(d0,A,B,k)
            if T['strict_derivative']:
                assert T['strict_secant'];C['strict_implication_controls']+=1
        C['polynomials']+=1
    atomic(a.out,dict(route='exact_lipschitz_endpoint_truth',counts=C,
       examples=dict(irrational_tangency=classify(t,F(1),F(2),F(5)),constant_derivative=classify([F(5)],F(1),F(2),F(5))),
       proof='For a nonzero polynomial inequality use exact real roots with multiplicity; an interior odd root forces both signs, otherwise one nonroot interior evaluation fixes sign. Strict derivative and strict distinct secants are different: a nonaffine polynomial derivative cannot stay at one equality level over any whole nonzero interval, and absolute average reaches K only with constant sign and equality everywhere on that interval. No use to judge unsupported general functions.'))
if __name__=='__main__':main()
