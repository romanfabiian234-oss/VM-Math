"""Exact subset-common witness cap under coupled quotas; no text labels or training."""
import argparse,json,time
from collections import deque,Counter
from itertools import product,combinations
from random import Random
from pathlib import Path
from experiment_queue import atomic

def cap_group(B,R,C,G,cap):
    nr,nc=len(R),len(C);G=set(G);assert G and 0<=cap<=nc
    s=nr+3*nc;t=s+1;g=s+2;ss=s+3;tt=s+4
    adj=[{} for _ in range(tt+1)];bal=[0]*(g+1);cells=[]
    def edge(u,v,c):
        assert c>=0 and v not in adj[u] and u not in adj[v]
        adj[u][v]=c;adj[v][u]=0
    def bound(u,v,l,h):
        if l>h:raise ValueError('invalid quota')
        bal[u]-=l;bal[v]+=l;edge(u,v,h-l)
    for i,(l,h) in enumerate(R):bound(s,i,l,h)
    for j,(l,h) in enumerate(C):
        a=nr+j;b=nr+nc+j;c=nr+2*nc+j
        edge(a,b,len(G)-1);edge(a,g,1);edge(g,b,nr*nc) if False else None
        # group overflow must feed its own column to preserve column quotas.
        # Split global cap through a shared edge would lose column identity.
    return None

def enumerate_mats(B,R,C):
    n=len(C)
    domains=[[v for v in product((0,1),repeat=n) if l<=sum(v)<=h and all(x==2 or x==y for x,y in zip(row,v))] for row,(l,h) in zip(B,R)]
    return [M for M in product(*domains) if all(l<=sum(c)<=h for c,(l,h) in zip(zip(*M),C))]

def count(M,G):return sum(all(M[i][j] for i in G) for j in range(len(M[0])))

def projected(B,R,C,G):
    """Naive project-away control, deliberately loses outside-column commitments."""
    from research_shared_witness_threshold_v694 import brute
    return brute([B[i] for i in G],[R[i] for i in G],[(max(0,l-(len(R)-len(G))),min(h,len(G))) for l,h in C])

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    rng=Random(6101);C=Counter();examples=[]
    for q in range(2400):
        nr=rng.randint(2,4);nc=rng.randint(1,4)
        B=[rng.choices(range(3),weights=(2,2,7),k=nc) for _ in range(nr)]
        def bounds(k,n):return [tuple(sorted(rng.choices(range(k+1),k=2))) for _ in range(n)]
        R=bounds(nc,nr);D=bounds(nr,nc);G=sorted(rng.sample(range(nr),rng.randint(1,nr-1)))
        mats=enumerate_mats(B,R,D);naive=projected(B,R,D,G);truth=min((count(M,G) for M in mats),default=None)
        C['boards']+=1;C['feasible']+=bool(mats);C['projection_mismatch']+=naive!=truth
        if naive!=truth and len(examples)<8:examples.append(dict(B=B,R=R,C=D,G=G,truth=truth,projected=naive,legal_worlds=len(mats)))
    atomic(a.out,dict(route='subgroup_projection_admission_audit',counts=C,counterexamples=examples,decision='Do not implement naive global overflow before preserving column identity; projection can discard coupled quota information.',scope='Brute-force typed diagnostic only; no raw-language advance.'))
if __name__=='__main__':main()
