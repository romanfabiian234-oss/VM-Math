"""Safeguarded exact secular solutions near repeated-axis hard cases."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction as F
from random import Random
from statistics import median
from math import isqrt
from time import process_time_ns
from pathlib import Path
from experiment_queue import atomic

GRID=10**27
def sqrt_enclose(x):
    w=isqrt((x*GRID*GRID)//1)
    return F(w,GRID),F(w+1,GRID)
def seal(x,upper):
    y=x*GRID
    return F(-((-y)//1) if upper else y//1,GRID)
def bracket(A,Z,mode):
    loA=min(A);parts=[(a-loA,a*z*z) for a,z in zip(A,Z) if z]
    if mode=='grouped':
        m=defaultdict(F)
        for a,w in parts:m[a]+=w
        parts=sorted(m.items())
    n=len(parts);W=sum(w for d,w in parts);W0=sum(w for d,w in parts if d==0)
    assert W>0 and W0>0 # actual positive secular root, not the exact hard case
    l=max(sqrt_enclose(W0)[0],sqrt_enclose(W)[0]-max(d for d,w in parts))
    h=sqrt_enclose(W)[1]-min(d for d,w in parts)
    assert l>0 and h>=l
    evals=0
    def f(t):
        nonlocal evals
        evals+=1
        return sum(w/(t+d)**2 for d,w in parts)-1
    def df(t):return -2*sum(w/(t+d)**3 for d,w in parts)
    fl,fh=f(l),f(h);assert fl>=0>=fh
    for i in range(150):
        if h-l<=l/F(10**8):return l,h,evals,n
        if mode=='grouped':
            lo=max(l,seal(l-fl/df(l),False))
            hi=min(h,seal((h*fl-l*fh)/(fl-fh),True))
            if lo>l or hi<h:
                l,h=lo,hi;fl,fh=f(l),f(h)
                assert fl>=0>=fh
                continue
        q=(l+h)/2;b=f(q)
        if b>=0:l=q;fl=b
        else:h=q;fh=b
    raise ValueError('relative tolerance not reached')
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    g=Random(623);C=Counter()
    for k in (3,8,12,16):
        A=[F(1),F(4),F(9)];Z=[F(1,10**k),F(1,5),F(2,9)]
        P=bracket(A,Z,'dense');Q=bracket(A,Z,'grouped')
        assert max(P[0],Q[0])<=min(P[1],Q[1])
        C['near_hard_scales']+=1
    S={}
    for dim in (128,768,3072):
        timings=defaultdict(list);counts=defaultdict(list);nterms=defaultdict(list)
        for i in range(3):
            A=[F((1+j%8)**2) for j in range(dim)]
            Z=[F(g.randint(1,7),20*dim) for j in range(dim)]
            Q={}
            for k in (('dense','grouped') if i%2 else ('grouped','dense')):
                t=process_time_ns();Q[k]=bracket(A,Z,k);timings[k].append((process_time_ns()-t)/1e6)
                counts[k].append(Q[k][2]);nterms[k].append(Q[k][3])
            P,Q=Q['dense'],Q['grouped']
            assert max(P[0],Q[0])<=min(P[1],Q[1])
            C['paired_large_roots']+=1
        S[dim]=dict(cpu_median_ms={k:median(v) for k,v in timings.items()},residual_calls={k:median(v) for k,v in counts.items()},terms={k:median(v) for k,v in nterms.items()})
    atomic(args.out,dict(route='verified_grouped_secular_refinement',controls=C,benchmarks=S,
       proof='Repeated axes contribute exactly one secular term with summed weights. On positive t the secular residual is strictly decreasing and convex. Its positive-side tangent supplies a lower root bound; its chord supplies an upper root bound. Both are rounded outward and signs are independently replayed. Exact hard cases are still handled separately, not hidden by approximate evaluation. Same 1e-8 relative t width; timings include grouping/derivative calls, and do not imply model latency.'))
if __name__=='__main__':main()
