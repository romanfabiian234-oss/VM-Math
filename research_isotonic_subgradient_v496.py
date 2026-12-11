"""Exact, independently auditable convex proof for fixed-order absolute timing."""
import argparse
from pathlib import Path
from random import Random
from time import process_time
from experiment_queue import atomic
from research_schedule_l1_projection_v495 import solve
from research_weighted_schedule_idle_v494 import verify

def transformed(rows,schedule):
    total=0;a=[];fit=[]
    for j,((p,d),(idx,s,e)) in enumerate(zip(rows,schedule,strict=True)):
        if idx!=j or e!=s+p:raise ValueError
        total+=p
        a.append(d-total);fit.append(e-total)
    return a,fit

def bounds(x,y):
    if x<y:return -1,-1
    if x>y:return 1,1
    return -1,1

def derive(a,x):
    if not x or x[0]<0 or any(u>v for u,v in zip(x,x[1:])):return None
    n=len(a);beta=[0]*n;g=[None]*n;mu=0
    l=0
    while l<n:
        r=l+1
        while r<n and x[r]==x[l]:r+=1
        dyn=[(0,0)]*(r-l+1)
        for j in range(r-1,l-1,-1):
            lo,hi=dyn[j-l+1];u,v=bounds(x[j],a[j]);z=max(0,lo+u)
            if z>hi+v:return None
            dyn[j-l]=(z,hi+v)
        that=dyn[0][0] if x[l]==0 else 0
        if that<dyn[0][0]:return None
        if x[l]==0:mu=that # there can only be one leading zero-valued block
        for j in range(l,r):
            lo,hi=dyn[j-l+1];u,v=bounds(x[j],a[j])
            q=max(lo,that-v)
            if q>min(hi,that-u):return None
            g[j]=that-q;beta[j]=q;that=q
        l=r
    return g,beta,mu

def verify_proof(a,x,p):
    if p is None or not x:return False
    g,lam,mu=p
    if not (len(g)==len(lam)==len(a)==len(x)):return False
    if any(type(t)!=int for t in [*g,*lam,mu]):return False
    if min(x)<0 or mu<0 or (mu and x[0]!=0) or min(lam)<0 or lam[-1]!=0:return False
    prev=mu
    for i,(ai,xi,gi,li) in enumerate(zip(a,x,g,lam)):
        if i+1<len(x) and (xi>x[i+1] or (li and xi!=x[i+1])):return False
        u,v=bounds(xi,ai)
        if not (u<=gi<=v) or gi+li!=prev:return False
        prev=li
    return True

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);args=p.parse_args()
    rng=Random(496);false=0;alt=0;corrupt=0;given=0
    for _ in range(2700):
        n=rng.randrange(1,32)
        rows=[(rng.randrange(1,11),rng.randrange(0,140)) for i in range(n)]
        v,sc=solve(rows);a,f=transformed(rows,sc)
        cert=derive(a,f);assert verify_proof(a,f,cert);given+=1
        # All times shifted right remain feasible; they needn't all be suboptimal.
        other=[q+rng.randint(1,10) for q in f] # sorted below to preserve nondecreasing shifts
        other=sorted(other)
        cost=sum(abs(u-vv) for u,vv in zip(a,other))
        p1=derive(a,other)
        if cost==v:assert verify_proof(a,other,p1);alt+=1
        else:assert cost>v and not verify_proof(a,other,p1);false+=1
        g,l,m=cert
        assert not verify_proof(a,f,(g,l,m+1))
        bad=g[:];bad[-1]=2
        assert not verify_proof(a,f,(bad,l,m))
        corrupt+=2
    big=[(rng.randrange(1,12),rng.randrange(1,10**9)) for j in range(24000)]
    _,sc=solve(big);a,f=transformed(big,sc)
    t=process_time();c=derive(a,f);compile_cpu=(process_time()-t)*1000
    t=process_time();assert verify_proof(a,f,c);ver_cpu=(process_time()-t)*1000
    atomic(args.out,dict(route='exact_isotonic_subgradient_receipt',proven_schedules=given,alternative_ties_accepted=alt,
      feasible_suboptimal_schedules_rejected=false,corrupt_proof_rejected=corrupt,large={'n':len(big),'construct_cpu_ms':compile_cpu,'verify_cpu_ms':ver_cpu},
      notes='Integer certificate verifies convex optimal timing for a fixed sequence; middle constraints are slope zero or breakpoint subgradients; no claim of optimal order.'))
if __name__=='__main__':main()
