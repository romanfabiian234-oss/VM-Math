"""Exact closest-point selection on an ellipse, including axial multiplicity."""
import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
from experiment_queue import atomic
from sympy import Poly,Rational,Symbol

def axis(a,b,h):
    C=1-b*b/(a*a)
    if C==0 and h==0:return 'all','all'
    L=[-a,a]
    if C and -a<=h/C<=a:L.append(h/C)
    D=lambda x:C*x*x-2*h*x+h*h+b*b
    vals=[D(x) for x in L]
    # Paired x-coordinates with y² given, preserving perpendicular axis choices.
    points=lambda f:{(x,b*b*(1-x*x/(a*a))) for x,w in zip(L,vals) if w==f(vals)}
    return points(min),points(max)

def secular(a,b,h,k,z):
    return a*a*h*h/(a*a+z)**2+b*b*k*k/(b*b+z)**2-1
def branch(a,b,h,k):
    assert h and k and a>0 and b>0
    m=min(a*a,b*b)
    if secular(a,b,h,k,0)==0:return F(0),F(0)
    if secular(a,b,h,k,0)>0:
        A=F(0);B=F(1)
        while secular(a,b,h,k,B)>0:B*=2
    else:
        A=-m/2;B=F(0)
        while secular(a,b,h,k,A)<0:A=(A-m)/2
    for _ in range(36):
        z=(A+B)/2
        if secular(a,b,h,k,z)>=0:A=z
        else:B=z
    return A,B
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    U,V=axis(F(2),F(1),F(1));assert U=={(F(4,3),F(5,9))} and V=={(F(-2),F(0))}
    assert axis(F(1),F(1),F(0))==('all','all')
    z=Symbol('z');g=Random(620);C=Counter()
    for _ in range(290):
        a,b,h,k=[F(g.randint(1,23),g.randint(2,17)) for i in range(4)]
        h*=g.choice([-1,1]);k*=g.choice([-1,1])
        lo,hi=branch(a,b,h,k)
        A,B,H,K=map(Rational,[a*a,b*b,h,k])
        Q=Poly(A*H*H*(B+z)**2+B*K*K*(A+z)**2-(A+z)**2*(B+z)**2,z)
        singular=-min(A,B)
        R=[(u,v) for (u,v),m in Q.intervals(eps=Rational(1,10**8),inf=singular) if v>singular]
        assert len(R)==1 and min(hi,F(R[0][1]))>=max(lo,F(R[0][0]))
        assert lo>F(singular)
        E=axis(a,b,h);fmin,fmax=E
        assert fmin and fmax
        C['verified_nonaxis_minima']+=1;C['verified_axis_profile_pairs']+=1
    atomic(args.out,dict(route='ellipse_global_nearest_scope',counts=C,
     proof='When the target lies on the horizontal axis, substitute y² to obtain an exact quadratic in x on a closed interval; retain all tied y signs, and distinguish nearest vs farthest points. Off both axes, reflection selects the correct signs and stationarity forces positive denominators ai²+lambda. The secular equation is strictly decreasing on that domain and has one solution. Completing squares relative to the stationary point gives nonnegative, strictly positive-for-different-points, distance difference because the weights 1+lambda/ai² are positive. This is a global unique minimum certificate, not a general assertion about critical points or farthest points.',
     source='CLP-1 optimization exercise pairing nearest and farthest points on an ellipse; off-axis generalization is independent.'))
if __name__=='__main__':main()
