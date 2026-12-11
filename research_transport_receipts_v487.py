"""Exact capacitated transport with residual-cycle verifier and independent brute controls."""
import argparse
from pathlib import Path
from itertools import product
from random import Random
from experiment_queue import atomic

def graph(cap,demand,cost,flow):
    m,n=len(cap),len(demand);src=m+n;snk=src+1
    left=[sum(row) for row in flow];right=[sum(row[j] for row in flow) for j in range(n)]
    arcs=[]
    def add(i,j,c,k,used,key):
        if c-used>0:arcs.append((i,j,c-used,k,key,1))
        if used>0:arcs.append((j,i,used,-k,key,-1))
    for i,c in enumerate(cap):add(src,i,c,0,left[i],None)
    for j,c in enumerate(demand):add(m+j,snk,c,0,right[j],None)
    for i,j in product(range(m),range(n)):
        add(i,m+j,demand[j],cost[i][j],flow[i][j],(i,j))
    return arcs,src,snk

def shortest(n,arc,source=None):
    d=[None]*n if source is not None else [0]*n;pred=[None]*n
    if source is not None:d[source]=0
    for t in range(n):
        update=False
        for a in arc:
            u,v,k,c,key,sign=a
            if d[u] is None:continue
            x=d[u]+c
            if d[v] is None or x<d[v]:
                d[v]=x;pred[v]=a;update=True
        if not update:return d,pred
    return None,None # negative residual cycle

def optimize(cap,demand,cost):
    if sum(cap)<sum(demand):return None
    m,n=len(cap),len(demand);flow=[[0]*n for i in cap];left=sum(demand)
    while left:
        arc,s,t=graph(cap,demand,cost,flow);D,P=shortest(t+1,arc,s)
        assert D is not None and P[t] is not None
        v=t;path=[]
        while v!=s:
            p=P[v];assert p is not None;path.append(p);v=p[0]
        d=min([left]+[k for _,_,k,_,_,_ in path])
        for u,v,k,c,key,sign in path:
            if key:
                i,j=key;flow[i][j]+=sign*d
        left-=d
    return flow

def verify(cap,demand,cost,flow):
    if len(flow)!=len(cap) or any(len(v)!=len(demand) for v in flow):
        return None
    if any(type(x)!=int or x<0 for r in flow for x in r):return None
    if any(sum(r)>c for r,c in zip(flow,cap)):return None
    if any(sum(row[j] for row in flow)!=c for j,c in enumerate(demand)):return None
    arcs,s,t=graph(cap,demand,cost,flow)
    dist,prev=shortest(t+1,arcs)
    if dist is None:return None
    assert all(c+dist[u]-dist[v]>=0 for u,v,k,c,key,sign in arcs)
    score=sum(k*x for r,rr in zip(flow,cost) for x,k in zip(r,rr))
    return score,dist

def brute(cap,demand,cost):
    m,n=len(cap),len(demand);best=None
    for v in product(*(range(q+1) for q in demand for i in cap)):
        rs=[[v[j*m+i] for j in range(n)] for i in range(m)]
        if any(sum(r)>c for r,c in zip(rs,cap)) or any(sum(r[j] for r in rs)!=d for j,d in enumerate(demand)):continue
        z=sum(k*x for r,rr in zip(rs,cost) for k,x in zip(rr,r))
        if best is None or z<best:best=z
    return best

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    cap=(1550,1450,1150);dem=(1750,500,1100)
    cost=((80,130,70),(140,130,150),(80,80,120))
    f=optimize(cap,dem,cost);z,d=verify(cap,dem,cost,f)
    flip=tuple(zip(*cost))
    f_t=optimize(cap,dem,flip);z_t,_=verify(cap,dem,flip,f_t)
    accepted_as_intended=verify(cap,dem,cost,f_t)
    assert z!=z_t and accepted_as_intended is None
    rng=Random(487);n=0;impossible=0;mutated=0
    for _ in range(1100):
        cap=tuple(rng.randrange(0,7) for j in range(3));dem=tuple(rng.randrange(0,4) for j in range(2))
        cost=[[rng.randint(-3,11) for j in dem] for i in cap]
        f1=optimize(cap,dem,cost);oracle=brute(cap,dem,cost)
        if oracle is None:assert f1 is None;impossible+=1
        else:
            assert verify(cap,dem,cost,f1)[0]==oracle;n+=1
            f2=[r[:] for r in f1];f2[0][0]+=1
            assert verify(cap,dem,cost,f2) is None;mutated+=1
    atomic(a.out,dict(route='table_binding_transport_certificate',held_case='optibench_108',
        correct_minimum_cents=z,residual_potentials=d,transposed_wrong_minimum_cents=z_t,
        transposed_witness_passes_correct_cost=False,generated_feasible_certificates=n,generated_infeasible=impossible,
        mutated_witnesses_rejected=mutated,notes='Common source roots 108/420 treated as one. Costs and shipment flows integer. A residual reduced cost proof verifies no cost-improving cycle.') )
if __name__=='__main__':main()
