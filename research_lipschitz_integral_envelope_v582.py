"""Sharp integral intervals from finite Lipschitz-valued sample constraints."""
import argparse,itertools
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
from statistics import median
from experiment_queue import atomic
from research_interval_lipschitz_anchors_v580 import feasible,upper_lower

def upper(P,k,x):return min(v+k*abs(x-u) for u,v in P)
def trap(f,V):return sum((y-x)*(f(x)+f(y))/2 for x,y in zip(V,V[1:]))
def exhaustive(P,k,A,B):
    X={A,B,*[x for x,v in P]}
    E=[(k,v-k*x) for x,v in P]+[(-k,v+k*x) for x,v in P]
    for (a,u),(b,v) in itertools.combinations(E,2):
        if a!=b:
            x=(v-u)/(a-b)
            if A<=x<=B:X.add(x)
    return trap(lambda x:upper(P,k,x),sorted(X))
def sweep(P,k,A,B):
    n=len(P);S=[None]*n;T=[None]*n
    for j in range(n):
        x,y=P[j];u=y-k*x;S[j]=u if j==0 else min(S[j-1],u)
    for j in reversed(range(n)):
        x,y=P[j];u=y+k*x;T[j]=u if j==n-1 else min(T[j+1],u)
    a0=P[0][0];b0=P[-1][0]
    out=(a0-A)*(T[0]-k*(a0+A)/2)+(B-b0)*(S[-1]+k*(B+b0)/2)
    K=2
    for i in range(n-1):
        x=P[i][0];y=P[i+1][0]
        f=lambda t:min(k*t+S[i],-k*t+T[i+1])
        V=[x,y]
        if k:
            h=(T[i+1]-S[i])/(2*k)
            if x<h<y:V.insert(1,h)
        K+=len(V)-1
        out+=trap(f,V)
    return out,K
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    c=lambda x:F(x)
    assert sweep([(c(0),c(0)),(c(1),c(0))],c(1),c(0),c(1))[0]==F(1,4)
    g=Random(582);C=Counter();rat=[]
    for i in range(420):
        A,B=c(0),c(50);k=F(g.randint(0,12),4)
        X=sorted(g.sample(range(51),g.randint(2,12)))
        center=lambda x:F(g.randrange(-8,9),4)
        b=center(0);s=k*F(g.randrange(-3,4),3)
        P=[(c(x),b+s*x-abs(center(0)),b+s*x+abs(center(0))) for x in X]
        assert feasible(P,k)
        U=[(x,h) for x,l,h in P];L=[(x,-l) for x,l,h in P]
        hi,m=sweep(U,k,A,B);lo,n=sweep(L,k,A,B);lo=-lo
        assert hi==exhaustive(U,k,A,B) and lo==-exhaustive(L,k,A,B) and lo<=hi
        assert lo<=(b+s*(A+B)/2)*(B-A)<=hi
        C['exact_agreements']+=2;C['linear_partition_pieces']+=m+n;C['roots']+=1
        # Uniform bound h uses max of a lower-corner envelope. Compare with an
        # easily certified coarser constant as a practical quadrature baseline.
        crude=(B-A)*min(abs(z)+k*max(x-A,B-x) for x,l,h in P for z in [max(abs(l),abs(h))])
        actual=max(abs(hi),abs(lo));assert actual<=crude
        if actual:rat.append(float(crude/actual))
    atomic(a.out,dict(route='sharp_integrated_error_interval',counts=C,median_ratio_crude_to_exact=median(rat),
      claim='With known Lipschitz constant and compatible interval observations, the pointwise cone envelopes are realized functions, so integrating them gives exact extreme total values. Linear sweep versus exhaustive intersections agrees. With no other information, this is not a single integral value. For uniformly convergent functions a common modulus gives a separate error certificate; do not infer convergence from finite samples alone.'))
if __name__=='__main__':main()
