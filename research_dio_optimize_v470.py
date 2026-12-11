"""Exact integer optimum: verifiable dual upper bound, objective-level lattice witnesses."""
import argparse
from pathlib import Path
from math import gcd
from random import Random
from time import process_time_ns
from statistics import median
from experiment_queue import atomic
from research_objective_assumption_v468 import enumerate_all,dual
from research_integer_endpoint_v469 import cap_search, points

def bezout(a,b):
    if b==0:return a,1,0
    g,x,y=bezout(b,a%b)
    return g,y,x-(a//b)*y

def level(n,t,a,b,p,q,z):
    g,x,y=bezout(abs(p),abs(q))
    if g==0:raise ValueError('nonzero objective required')
    scale,rem=divmod(z,g)
    if rem:return None
    x*=scale if p>=0 else -scale;y*=scale if q>=0 else -scale
    dx,dy=q//g,-p//g
    lo=hi=None
    for coef,rhs in [(-dx,x),(-dy,y),(dx+dy,n-x-y),(a*dx+b*dy,t-a*x-b*y)]:
        if coef>0:
            bound=rhs//coef;hi=bound if hi is None else min(hi,bound)
        elif coef<0:
            bound=-((-rhs)//coef);lo=bound if lo is None else max(lo,bound)
        elif rhs<0:return None
    if lo is None or hi is None or lo>hi:return None
    return x+lo*dx,y+lo*dy,dx,dy,hi-lo+1

def hybrid(n,t,a,b,p,q):
    # No search for trivially monotone objectives. Reverse axes only for numeric cost.
    gcd_ab=gcd(a,b); kx=min(n+1,t//a+1,b//gcd_ab);ky=min(n+1,t//b+1,a//gcd_ab)
    if p>0 and q>0 and min(kx,ky)>=60:
        g=gcd(p,q);bound,*_=dual(n,t,a,b,p,q)
        z=(bound//g)*g
        # Small bounded number of level checks, then exact fallback, never approximation.
        for attempt in range(32):
            r=level(n,t,a,b,p,q,z)
            if r:return z,('level',r,attempt+1)
            z-=g
    flip=p>0 and (q<=0 or ky<kx)
    score,ws=cap_search(n,t,b,a,q,p) if flip else cap_search(n,t,a,b,p,q)
    return score,('flipped' if flip else 'slice',ws,0)

def unpack(n,t,a,b,desc):
    route,r,_=desc
    if route=='level':
        x,y,dx,dy,k=r
        return sorted((x+i*dx,y+i*dy) for i in range(k))
    if route=='slice':return points(n,t,a,b,r)
    return sorted((x,y) for y,x in points(n,t,b,a,r))

def runtime(fn,args,rep):
    times=[]
    for _ in range(rep):
        start=process_time_ns();out=fn(*args);times.append(process_time_ns()-start)
    return out,median(times)/1e6

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True);cli.add_argument('--threads',type=int,required=True);args=cli.parse_args()
    rng=Random(470);counts={};direct_level_checks=0;tested=0
    for i in range(2100):
        wide=i<1200
        n=rng.randint(60,110) if wide else rng.randint(0,50)
        a,b=rng.choices(range(63,200) if wide else range(1,35),k=2);t=rng.randrange(0,n*max(a,b)+1)
        p,q=rng.choices(range(1,50) if wide else range(-6,50),k=2)
        row=n,t,a,b,p,q
        score,truth,cnt=enumerate_all(*row);tested+=cnt
        got,desc=hybrid(*row);counts[desc[0]]=counts.get(desc[0],0)+1
        assert (got,unpack(*row[:4],desc))==(score,truth),row
        if p or q:
            for val in (score,score+1,score+gcd(p,q)):
                rec=level(*row,val)
                assert (rec is not None)==(val==score)
                if rec:assert unpack(*row[:4],('level',rec,1))==truth
                direct_level_checks+=1
    large=(1_000_000,140_003_300_000,100003,150001,8,10)
    (hy,desc),fast=runtime(hybrid,large,9)
    (old,oldcert),slow=runtime(cap_search,large,3)
    assert hy==old and unpack(*large[:4],desc)==points(*large[:4],oldcert)
    atomic(args.out,dict(route='dual_and_objective_lattice_hybrid',generated_families=2100,enumerated_feasible_points=tested,
           candidate_level_checks=direct_level_checks,method_counts=counts,large_synthetic={'optimum':hy,'path':desc[0],
           'level_checks':desc[2],'old_residue_cpu_ms':slow,'hybrid_cpu_ms':fast},status='exact comparison; no new model training'))
if __name__=='__main__':main()
