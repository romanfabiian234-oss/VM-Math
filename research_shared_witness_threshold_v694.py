"""Count guaranteed shared witnesses via one shared overflow budget."""
import argparse
from collections import Counter,deque
from itertools import product,combinations
from pathlib import Path
from random import Random
from time import process_time_ns
from experiment_queue import atomic
from research_scope_coupled_degrees_v693 import feasible

def at_most(B,R,C,cap):
    nr,nc=len(R),len(C)
    s,t,g=nr+2*nc,nr+2*nc+1,nr+2*nc+2
    ss,tt=g+1,g+2
    adj=[{} for _ in range(tt+1)];D=[0]*(g+1);cells=[]
    def edge(u,v,c):
        assert v not in adj[u] and u not in adj[v]
        adj[u][v]=c;adj[v][u]=0
    def bound(u,v,l,h):
        assert 0<=l<=h
        D[u]-=l;D[v]+=l;edge(u,v,h-l)
    for i,(l,h) in enumerate(R):bound(s,i,l,h)
    for j,(l,h) in enumerate(C):
        k=nr+j;split=nr+nc+j
        bound(k,split,l,h)
        edge(split,t,nr-1)
        edge(split,g,1)
    edge(g,t,cap);edge(t,s,nr*nc)
    for i,row in enumerate(B):
        for j,b in enumerate(row):
            if b:
                l=int(b==1);bound(i,nr+j,l,1);cells.append((i,j,l))
    need=0
    for i,x in enumerate(D):
        if x>0:edge(ss,i,x);need+=x
        if x<0:edge(i,tt,-x)
    while need:
        todo=deque([ss]);parent={ss:ss}
        while todo and tt not in parent:
            u=todo.popleft()
            for v,c in adj[u].items():
                if c and v not in parent:
                    parent[v]=u;todo.append(v)
        if tt not in parent:return None
        arcs=[];v=tt
        while v!=ss:
            u=parent[v];arcs.append((u,v));v=u
        amount=min(adj[u][v] for u,v in arcs);need-=amount
        for u,v in arcs:
            adj[u][v]-=amount;adj[v][u]+=amount
    M=[[0]*nc for _ in R]
    for i,j,l in cells:M[i][j]=l+adj[nr+j][i]
    assert sum(all(c) for c in zip(*M))<=cap
    assert all(l<=sum(row)<=h for row,(l,h) in zip(M,R))
    assert all(l<=sum(col)<=h for col,(l,h) in zip(zip(*M),C))
    assert all(x==2 or x==y for u,v in zip(B,M) for x,y in zip(u,v))
    return M

def brute(B,R,C):
    n=len(C)
    domains=[[z for z in product((0,1),repeat=n) if l<=sum(z)<=h and all(a==2 or a==b for a,b in zip(row,z))]
             for row,(l,h) in zip(B,R)]
    v=[]
    for M in product(*domains):
        cols=list(zip(*M))
        if all(l<=sum(c)<=h for c,(l,h) in zip(cols,C)):
            v.append(sum(all(c) for c in cols))
    return min(v,default=None)

def subsets(B,R,C,k):
    for J in combinations(range(len(C)),k):
        U=set(J)
        if feasible(B,R,[(l,h if j in U else min(len(R)-1,h)) for j,(l,h) in enumerate(C)]):
            return True
    return False

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rng=Random(694);t=Counter()
    for _ in range(1500):
        nr=rng.randrange(1,4);nc=rng.randrange(1,5)
        def bounds(limit,n):
            return [tuple(sorted(rng.choices(range(limit+1),k=2))) for _ in range(n)]
        B=[rng.choices(range(3),weights=(2,2,5),k=nc) for _ in range(nr)]
        R=bounds(nc,nr);C=bounds(nr,nc);m=brute(B,R,C)
        t['infeasible' if m is None else 'min_shared_'+str(m)]+=1
        for k in range(nc+1):
            assert (at_most(B,R,C,k) is not None)==(m is not None and m<=k)
            t['checked_thresholds']+=1
    ns_flow=ns_sets=0
    for _ in range(12):
        nr,nc=5,9;B=[[2]*nc for _ in range(nr)]
        # Very dense but not fixed: no completion with at most 3 full columns.
        k=3;R=[(8,9)]*nr;C=[(3,5)]*nc
        for i in rng.sample(range(nr),2):
            B[i][rng.randrange(nc)]=1
        s=process_time_ns();x=at_most(B,R,C,k) is not None;ns_flow+=process_time_ns()-s
        s=process_time_ns();y=subsets(B,R,C,k);ns_sets+=process_time_ns()-s
        assert not x and x==y
    atomic(a.out,dict(route='shared_witness_lower_threshold_circulation',counts=t,wide_dense_comparisons=12,
        cpu_ns_flow=ns_flow,cpu_ns_subsets=ns_sets,
        scope='Feasibility of at most k shared columns (so infeasibility on an otherwise feasible base certifies at least k+1). Not max-shared optimization. Speed comparison limited to 12 deliberate dense infeasible-at-threshold fixtures.'))
if __name__=='__main__':
    main()
