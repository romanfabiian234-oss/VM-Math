"""Column-identity-preserving min-cost circulation for subgroup-common witnesses."""
import argparse,time,resource,json
from collections import Counter
from itertools import combinations,product
from pathlib import Path
from random import Random
from experiment_queue import atomic
from cmp61s_subgroup import enumerate_mats,count,projected

class Network:
    def __init__(self,n):self.a=[[] for _ in range(n)]
    def edge(self,u,v,cap,cost=0):
        a=[v,len(self.a[v]),cap,cost];b=[u,len(self.a[u]),0,-cost]
        self.a[u].append(a);self.a[v].append(b);return (u,len(self.a[u])-1)
    def mincost(self,s,t,want):
        n=len(self.a);cost=0;flow=0
        while flow<want:
            d=[float('inf')]*n;d[s]=0;p=[None]*n
            for _ in range(n-1):
                changed=False
                for u,adj in enumerate(self.a):
                    if d[u]==float('inf'):continue
                    for k,(v,rev,cap,c) in enumerate(adj):
                        if cap and d[u]+c<d[v]:d[v]=d[u]+c;p[v]=(u,k);changed=True
                if not changed:break
            if p[t] is None:return None
            cur=t;arcs=[]
            while cur!=s:
                u,k=p[cur];arcs.append((u,k));cur=u
                assert len(arcs)<=n
            push=min([want-flow]+[self.a[u][k][2] for u,k in arcs])
            for u,k in arcs:
                e=self.a[u][k];e[2]-=push;self.a[e[0]][e[1]][2]+=push
            flow+=push;cost+=push*d[t]
        return cost

def solve(B,R,C,G,weights=None,caps=None):
    nr,nc=len(R),len(C);G=set(G);assert G
    weights=weights or [1]*nc;assert all(w>=0 for w in weights)
    s=nr+2*nc;t=s+1;ss=s+2;tt=s+3
    N=Network(tt+1);bal=[0]*(t+1);cells=[]
    def bound(u,v,l,h,cost=0):
        if l>h:raise ValueError('invalid quota')
        bal[u]-=l;bal[v]+=l;return N.edge(u,v,h-l,cost)
    for i,(l,h) in enumerate(R):bound(s,i,l,h)
    for j,(l,h) in enumerate(C):
        gj=nr+j;cj=nr+nc+j
        if caps is None:
            N.edge(gj,cj,len(G)-1,0);N.edge(gj,cj,1,weights[j])
        else:N.edge(gj,cj,caps[j],0)
        bound(cj,t,l,h)
    for i,row in enumerate(B):
        for j,b in enumerate(row):
            if b:
                l=int(b==1);v=nr+j if i in G else nr+nc+j
                edge=bound(i,v,l,1);cells.append((i,j,l,edge))
    N.edge(t,s,nr*nc)
    want=0
    for i,b in enumerate(bal):
        if b>0:N.edge(ss,i,b);want+=b
        if b<0:N.edge(i,tt,-b)
    optimum=N.mincost(ss,tt,want)
    if optimum is None:return None
    M=[[0]*nc for _ in R]
    for i,j,l,(u,k) in cells:
        edge=N.a[u][k];M[i][j]=l+N.a[edge[0]][edge[1]][2]
    assert all(l<=sum(row)<=h for row,(l,h) in zip(M,R))
    assert all(l<=sum(col)<=h for col,(l,h) in zip(zip(*M),C))
    assert all(x==2 or x==y for row,mat in zip(B,M) for x,y in zip(row,mat))
    if caps is None:
        assert optimum==sum(w*all(M[i][j] for i in G) for j,w in enumerate(weights))
    else:assert all(sum(M[i][j] for i in G)<=caps[j] for j in range(nc))
    return optimum,M

def subset(B,R,C,G):
    n=len(C);g=len(G)
    for k in range(n+1):
        for J in combinations(range(n),k):
            U=set(J);z=solve(B,R,C,G,caps=[g if j in U else g-1 for j in range(n)])
            if z is not None:return k
    return None

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--mode',choices=['small','medium'],default='small');p.add_argument('--cases',type=int,default=4000)
    a=p.parse_args();rng=Random(6102 if a.mode=='small' else 6103);C=Counter();examples=[];start=time.time();cpu=time.process_time();net_time=ref_time=0
    for k in range(a.cases):
        if a.mode=='small':nr=rng.randint(2,4);nc=rng.randint(1,4)
        else:nr=rng.randint(4,10);nc=rng.randint(5,10)
        # Half are world-anchored to avoid drowning an equivalence audit in infeasibility.
        W=[[rng.randrange(2) for j in range(nc)] for i in range(nr)]
        B=[[x if rng.random()<.3 else 2 for x in row] for row in W]
        if k%2:
            def q(limit,n):return [tuple(sorted(rng.choices(range(limit+1),k=2))) for _ in range(n)]
            R=q(nc,nr);D=q(nr,nc)
        else:
            def around(vals,limit):return [(rng.randint(0,x),rng.randint(x,limit)) for x in vals]
            R=around([sum(r) for r in W],nc);D=around([sum(c) for c in zip(*W)],nr)
        G=sorted(rng.sample(range(nr),rng.randint(1,nr)))
        s=time.process_time();z=solve(B,R,D,G);net_time+=time.process_time()-s
        m=None if z is None else z[0]
        s=time.process_time()
        if a.mode=='small':
            mats=enumerate_mats(B,R,D);truth=min((count(M,G) for M in mats),default=None)
            weighted=[rng.randint(0,5) for _ in range(nc)];zw=solve(B,R,D,G,weights=weighted)
            tw=min((sum(w*all(M[i][j] for i in G) for j,w in enumerate(weighted)) for M in mats),default=None)
            assert (None if zw is None else zw[0])==tw
            C['weighted_checks']+=1
            naive=projected(B,R,D,G)
            if mats and naive!=truth:
                C['feasible_projection_mismatch']+=1
                if len(examples)<5:examples.append(dict(B=B,R=R,C=D,G=G,minimum=truth,projected=naive))
        else:truth=subset(B,R,D,G)
        ref_time+=time.process_time()-s
        assert m==truth,(B,R,D,G,m,truth)
        C['cases']+=1;C['feasible']+=m is not None
        if m is not None:C['min_shared_'+str(m)]+=1
    atomic(a.out,dict(route='subgroup_min_cost_circulation_'+a.mode,counts=C,counterexamples=examples,net_cpu_s=net_time,reference_cpu_s=ref_time,cpu_s=time.process_time()-cpu,wall_s=time.time()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='Exact typed finite relation only; all external-row column quotas preserved; nonnegative weighted objective verified on small worlds. No prose binding or model training.'))
if __name__=='__main__':main()
