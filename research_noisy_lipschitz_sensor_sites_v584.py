"""Optimal discrete deterministic sample positions with sensor-specific error bounds."""
import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
from random import Random
from experiment_queue import atomic
from research_lipschitz_integral_envelope_v582 import sweep

def optimum(P,K,a,b,n):
    assert sorted(P)==list(P) and 0<n<=len(P)
    if K==0:
        i=min(range(len(P)),key=lambda j:P[j][1])
        return P[i][1]*(b-a),(i,)
    m=len(P)
    tail=[e*(b-x)+K*(b-x)**2/2 for x,e in P]
    dp={i:(e*(x-a)+K*(x-a)**2/2,(i,)) for i,(x,e) in enumerate(P)}
    edges={}
    for j,(x,e) in enumerate(P):
        for i,(y,d) in enumerate(P[:j]):
            h=x-y
            if abs(e-d)>=K*h:continue
            mid=(h+(e-d)/K)/2
            assert 0<mid<h
            left=d*mid+K*mid*mid/2
            right=e*(h-mid)+K*(h-mid)**2/2
            edges[i,j]=left+right
    answer=min((z+tail[i],w) for i,(z,w) in dp.items())
    for k in range(2,n+1):
        nxt={}
        for (i,j),c in edges.items():
            if i not in dp:continue
            q,site=dp[i];v=(q+c,site+(j,))
            if j not in nxt or v<nxt[j]:nxt[j]=v
        if not nxt:break
        answer=min(answer,min((z+tail[i],w) for i,(z,w) in nxt.items()))
        dp=nxt
    return answer

def brute(P,K,a,b,n):
    best=None
    for s in combinations(range(len(P)),n):
        z=sweep([P[k] for k in s],K,a,b)[0]
        if best is None or best>z:best=z
    return best

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    g=Random(584);C=Counter();A=F(0);B=F(15)
    for i in range(420):
        m=g.randint(3,10);n=g.randint(1,m);k=F(g.randrange(13),4)
        P=[(F(x),F(g.randrange(16),4)) for x in sorted(g.sample(range(16),m))]
        v,s=optimum(P,k,A,B,n)
        assert v==brute(P,k,A,B,n)
        assert sweep([P[j] for j in s],k,A,B)[0]==v
        assert all(abs(P[i][1]-P[j][1])<k*(P[j][0]-P[i][0]) for i,j in zip(s,s[1:])) if k else not len(s)>1
        if len(s)<n:C['redundant_available_sites']+=1
        C['finite_site_catalogues']+=1
    eta=F(1,10);n=9;A=F(0);B=F(1);K=F(2)
    P=[(F(2*j+1,2*n),eta) for j in range(n)]
    assert optimum(P,K,A,B,n)[0]==eta+K/(4*n)
    atomic(a.out,dict(route='noisy_deterministic_minimax_lipschitz_sites',counts=C,
      proof='For bounded unknown noise, the all-zero oracle allows opposite cone envelopes, giving worst error at least their integral. For any responses, interval cones bound pointwise width by twice this same noise-and-distance envelope, so averaging the integrated bounds attains the radius. A globally dominated cone can be removed. In the active chain, adjacent strictly compatible cones meet once between their centers and no nonadjacent cone is smaller. A shortest ordered path with a cardinality bound gives the exact value; independent exhaustive subset search checks it. Equal noise adds eta times the interval length. No probability model or average-case interpretation.'))
if __name__=='__main__':main()
