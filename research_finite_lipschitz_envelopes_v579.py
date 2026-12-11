"""Exact value-set and sharp magnitude for sampled Lipschitz functions."""
import argparse,itertools
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
from experiment_queue import atomic

def check(P,k):
    # For sorted unique locations, adjacent tests imply every pair by telescoping.
    assert k>=0 and sorted(P)==list(P)
    return all(a<b and abs(x-y)<=k*(b-a) for (a,x),(b,y) in zip(P,P[1:]))
def range_at(P,k,t):
    return max(y-k*abs(t-x) for x,y in P),min(y+k*abs(t-x) for x,y in P)
def direct_upper(P,k,A,B):
    # All pair intersections of all half-line functions, then actual evaluation.
    c={A,B,*[x for x,z in P]}
    lines=[(k,y-k*x) for x,y in P]+[(-k,y+k*x) for x,y in P]
    for (s,x),(t,y) in itertools.combinations(lines,2):
        if s!=t:
            v=(y-x)/(s-t)
            if A<=v<=B:c.add(v)
    return max((range_at(P,k,t)[1],t) for t in c)
def linear_upper(P,k,A,B):
    X=[x for x,y in P];N=len(P);S=[];T=[None]*N
    for i,(x,y) in enumerate(P):
        t=y-k*x;S.append(t if i==0 else min(t,S[-1]))
    for i in reversed(range(N)):
        x,y=P[i];t=y+k*x;T[i]=t if i==N-1 else min(t,T[i+1])
    vals=[(k*(X[0]-A)+P[0][1],A),(k*(B-X[-1])+P[-1][1],B)]
    vals.extend((y,x) for x,y in P)
    if k>0:
        for i in range(N-1):
            c=(T[i+1]-S[i])/(2*k)
            if X[i]<=c<=X[i+1]:vals.append((k*c+S[i],c))
    z,x=max(vals);assert range_at(P,k,x)[1]==z
    return z,x
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    e=list(map(lambda x:(F(x),F(0)),[0,1]))
    assert linear_upper(e,F(3),F(0),F(1))==(F(3,2),F(1,2))
    G=Random(579);C=Counter()
    for i in range(420):
        A,B=F(0),F(12);K=F(G.randint(0,14),4);n=G.randint(2,9)
        P=[];v=F(G.randint(-8,8),3)
        for x in sorted(G.sample(range(13),n)):
            t=F(x)
            if P:v+=K*(t-P[-1][0])*F(G.randint(-4,4),4)
            P.append((t,v))
        assert check(P,K)
        assert all(abs(v-y)<=K*abs(t-x) for (t,v),(x,y) in itertools.combinations(P,2))
        for m in (1,-1):
            Q=[(x,m*v) for x,v in P]
            u,c=linear_upper(Q,K,A,B)
            assert u==direct_upper(Q,K,A,B)[0]
            if c not in {x for x,y in Q}:assert check(sorted(Q+[(c,u)]),K)
            y=F(G.randint(0,26),3);l,h=range_at(Q,K,y)
            assert l<=h
            for v in [l,(l+h)/2,h]:
                if y not in {x for x,t in Q}:assert check(sorted(Q+[(y,v)]),K)
            C['point_and_global_branches']+=1
        C['independent_generated_anchor_sets']+=1
    atomic(a.out,dict(route='exact_finite_lipschitz_envelopes',controls=C,
      source_special_case='Lebl Basic Analysis exercise 3.4.14: endpoints zero, K≥0, sharp maximum magnitude K/2 and midpoint tent witness.',
      proof='Each sample restricts a queried value to a closed radius interval. The intersection is exact, since adding an allowed value preserves pairwise compatibility and the minimum of upper cones extends the data with slope at most K. Global maximum of the upper envelope (and minimum by negation) uses linear scans of the two opposite-slope cone families, independently matched by exhaustive line intersections. This answers a guaranteed magnitude bound, not an exact unknown function value.'))
if __name__=='__main__':main()
