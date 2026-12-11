"""Exact rational Lipschitz claims without silently removing undefined points."""
import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
from experiment_queue import atomic
from research_exact_polynomial_modulus_v569 import der,trim,evalp
from research_exact_lipschitz_boundary_v570 import sign_root
from research_hybrid_lipschitz_gate_v571 import power_mult

def add(a,b,k=1):
    ans=[F(0)]*max(len(a),len(b))
    for i,x in enumerate(a):ans[i]+=x
    for i,x in enumerate(b):ans[i]+=k*x
    return trim(ans)
def numerator(P,Q):
    return add(power_mult(der(P),Q),power_mult(P,der(Q)),-1)
def certify(P,Q,a,b,K):
    assert a<b and K>=0
    P,Q=trim(P),trim(Q)
    _,zero=sign_root(Q,a,b)
    if zero:return dict(status='undefined_on_claimed_domain')
    D=numerator(P,Q);S=power_mult(Q,Q)
    rhs=[K*x for x in S]
    I=add(rhs,D);V=add(rhs,D,-1)
    bound1,z1=sign_root(I,a,b);bound2,z2=sign_root(V,a,b);ok=bound1 and bound2
    return dict(status='defined',weak=ok,strict_derivative=ok and not(z1 or z2),
                strict_secant=ok and I!=[0] and V!=[0])

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);A=p.parse_args()
    out={}
    assert certify([-1,0,1],[-1,1],F(0),F(2),F(1))['status']=='undefined_on_claimed_domain'
    assert certify([1,1],[1],F(0),F(2),F(1))==dict(status='defined',weak=True,strict_derivative=False,strict_secant=False)
    assert certify([-1,0,1],[-1,1],F(0),F(9,10),F(1))==dict(status='defined',weak=True,strict_derivative=False,strict_secant=False)
    assert certify([1],[0,1],F(2),F(3),F(1,4))==dict(status='defined',weak=True,strict_derivative=False,strict_secant=True)
    g=Random(573);C=Counter()
    for i in range(420):
        a=F(g.randint(-4,2),4);b=a+F(g.randint(1,7),4)
        X=trim([F(g.randint(-6,6),3) for j in range(g.randint(2,5))])
        P=trim([F(g.randint(-6,6),3) for j in range(g.randint(2,6))])
        if i%4==0:
            c=(a+b)/2
            Q=power_mult(X,[-c,1])
            z=certify(power_mult(P,[-c,1]) if i%8==0 else P,Q,a,b,F(100))
            assert z['status']=='undefined_on_claimed_domain';C['undefined_domain_cases']+=1
            continue
        floor=F(g.randint(1,9),3);Q=add(power_mult(X,X),[floor])
        D=numerator(P,Q);M=max(abs(a),abs(b));upper=sum(abs(q)*M**j for j,q in enumerate(D))/floor**2
        maxp=max(abs(evalp(D,a+(b-a)*F(j,13)))/evalp(Q,a+(b-a)*F(j,13))**2 for j in range(14))
        assert certify(P,Q,a,b,upper)['weak']
        if maxp>0:assert not certify(P,Q,a,b,maxp/2)['weak'];C['verified_negative_derivative_points']+=1
        vals=[evalp(P,a+(b-a)*F(j,13))/evalp(Q,a+(b-a)*F(j,13)) for j in range(14)]
        assert max(abs(z-w)/(F(j-k,13)*(b-a)) for j,z in enumerate(vals) for k,w in enumerate(vals[:j]))<=upper
        C['positive_bound_cases']+=1
    atomic(A.out,dict(route='rational_lipschitz_domain_guard',controls=C,
       proof='Reject original denominator roots before cancellation. On a compact interval with no denominator roots, Q²>0 and the weak derivative bound is equivalent to two polynomial nonnegativity checks. A strict distinct secant follows unless an equality derivative is identically attained on a whole interval (an exact polynomial identity); zeroes at isolated points need not falsify it. Undefined examples are not relabeled as continuous extensions.'))
if __name__=='__main__':main()
