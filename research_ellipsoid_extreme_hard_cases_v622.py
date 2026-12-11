"""Nearest/farthest certificates on an ellipsoid, including every tied solution."""
import argparse
from fractions import Fraction as F
from pathlib import Path
from random import Random
from collections import Counter
from sympy import Rational,Symbol,Poly,expand
from experiment_queue import atomic

def secular(A,z,D,t):
    return sum(q*v*v/(d+t)**2 for q,v,d in zip(A,z,D) if v)
def certify(A,z,which):
    assert all(v>0 for v in A) and len(A)==len(z)
    cut=min(A) if which=='near' else max(A)
    sign=1 if which=='near' else -1
    D=[abs(a-cut) for a in A];free=[i for i,x in enumerate(D) if not x]
    if not any(z[i] for i in free):
        S=secular(A,z,D,F(0))
        if S<=1:
            W=[sign*a*y/d if d else F(0) for a,y,d in zip(A,z,D)]
            radius_sq=cut*(1-S)
            return ('boundary_unique' if not radius_sq else 'two_points' if len(free)==1 else 'sphere'),(W,radius_sq,free,cut,sign)
    H=F(1)
    while secular(A,z,D,H)>1:H*=2
    L=H/2
    while secular(A,z,D,L)<1:L/=2
    for i in range(32):
        q=(L+H)/2
        if secular(A,z,D,q)>=1:L=q
        else:H=q
    return 'regular_unique',(L,H,D,cut,sign)
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    assert certify([F(4),F(1)],[F(1),F(0)],'near')[0]=='two_points'
    assert certify([F(4),F(1)],[F(1),F(0)],'far')[0]=='regular_unique'
    assert certify([F(1),F(1),F(4)],[F(0),F(0),F(1)],'near')[0]=='sphere'
    assert certify([F(1),F(4),F(4)],[F(1),F(0),F(0)],'far')[0]=='sphere'
    assert certify([F(1),F(4)],[F(0),F(3,2)],'near')[0]=='boundary_unique'
    g=Random(621);C=Counter();X=Symbol('x')
    for i in range(300):
        d=g.randint(2,7);A=[F(g.randint(1,8)**2) for j in range(d)]
        z=[F(g.randint(-12,12),g.randint(1,9)) if g.random()<.65 else F(0) for j in range(d)]
        for kind in ('near','far'):
            label,P=certify(A,z,kind);C[kind+'_'+label]+=1
            if label=='regular_unique':
                lo,hi,D,cut,sign=P
                assert secular(A,z,D,lo)>=1>=secular(A,z,D,hi)
                # Independent algebraic isolation on coalesced denominator distances.
                E={t for v,t in zip(z,D) if v}
                if len(E)<=3:
                    q=1
                    for t in E:q*= (X+Rational(t))**2
                    P0=-q
                    for a,b,t in zip(A,z,D):
                        if b:P0+=Rational(a*b*b)*Poly(q,X,domain='QQ').exquo(Poly((X+Rational(t))**2,X,domain='QQ')).as_expr()
                    I=Poly(expand(P0),X,domain='QQ').intervals(inf=0,eps=Rational(1,10**10))
                    S=[(u,v) for (u,v),m in I if v>0]
                    assert len(S)==1 and min(F(S[0][1]),hi)>=max(F(S[0][0]),lo)
                    C['independent_root_checks']+=1
            else:
                W,rs,free,cut,sign=P;assert all(z[i]==0 for i in free)
                assert sum(y*y/a for y,a in zip(W,A))+rs/cut==1
                for j in range(d):
                    assert (1-cut/A[j])*W[j]==z[j]
    atomic(args.out,dict(route='ellipsoid_all_extrema_hard_case',counts=C,
       proof='For the ellipsoid with squared axes A_i, a stationary point satisfies (1+lambda/A_i)x_i=p_i. Choosing lambda≥−min A_i for a minimum (or ≤−max A_i for a maximum) makes the exact difference of objective values a signed quadratic with those coefficients. With strict sign this proves global uniqueness. At an endpoint multiplier the fixed coordinates may leave leftover squared radius in the free equal-axis block; every point on that sphere is an optimizer, and these exhaust equality. Bisection is on a monotone secular equation, with a separate exact endpoint feasibility test. No stochastic or approximate uniqueness claims.'))
if __name__=='__main__':main()
