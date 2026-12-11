"""Exact cheap Lipschitz gate, falling back on exact roots at genuinely hard equality."""
import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
from statistics import median
from time import process_time_ns
from experiment_queue import atomic
from research_exact_polynomial_modulus_v569 import trim,bern,split,upper,bound
from research_exact_lipschitz_boundary_v570 import classify

def ref(d,a,b,K):
    return classify(d,a,b,K),'exact_roots'
def by(h,d,K):
    return dict(weak_lipschitz=True,strict_derivative=h,strict_secant=not(len(d)==1 and abs(d[0])==K))
BAD=dict(weak_lipschitz=False,strict_derivative=False,strict_secant=False)
def adaptive(d,a,b,K,depth=2):
    d=trim(d);A=bern(d,a,b);st=[(A,0)];strict=True
    while st:
        C,i=st.pop()
        if max(abs(C[0]),abs(C[-1]))>K:return BAD,'point_witness'
        if upper(C)<=K:
            # Positive interior Bernstein weights are a strict convex mix unless
            # all coefficients saturate the same signed boundary.
            strict=strict and abs(C[0])<K and abs(C[-1])<K
            continue
        if i==depth:return ref(d,a,b,K)
        P,Q=split(C);st.extend(((Q,i+1),(P,i+1)))
    return by(strict,d,K),'bernstein_proof'

def power_mult(a,b):
    c=[F(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):c[i+j]+=x*y
    return c
def cases():
    g=Random(571)
    for j in range(540):
        if j>=420:
            # p' = K - positive polynomial squared, interior roots irrational in many cases.
            N=F(g.randint(15,47),12);a,b=F(1),F(2)
            R=power_mult([-N,0,1],[-N,0,1])
            K=1+max((evalp(R,t) for t in [a,b]))
            d=[-r for r in R];d[0]+=K
            for e in [F(-1,256),F(0),F(1,256)]:
                yield 'tangency',d,a,b,K+e
        else:
            a=F(g.randint(-6,1),4);b=a+F(g.randint(1,8),4)
            d=trim([F(g.randint(-30,30),8) for _ in range(g.randint(2,11))])
            lo,hi,*_=bound(d,a,b,F(1,16384))
            if j%3==0:yield 'above',d,a,b,hi+F(1,512)
            elif j%3==1:yield 'below',d,a,b,max(F(0),lo-F(1,512))
            else:yield 'interval_edge',d,a,b,(lo+hi)/2
def evalp(c,x):
    out=F(0)
    for q in c[::-1]:out=out*x+q
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    C={};M={}
    for i,(k,d,l,h,K) in enumerate(cases()):
        time={};vals={}
        methods=[('full',ref),('adaptive',adaptive)]
        if i%2:methods.reverse()
        for alias,f in methods:
            s=process_time_ns();q,n=f(d,l,h,K);time[alias]=(process_time_ns()-s)/1e6
            vals[alias]=(q,n)
        u,v=vals['full'][0],vals['adaptive'][0];assert u==v
        e=C.setdefault(k,Counter());e['checks']+=1;e[vals['adaptive'][1]]+=1
        e['weak_valid']+=u['weak_lipschitz'];e['strict_distinct_secant_not_derivative']+=u['strict_secant'] and not u['strict_derivative']
        ms=M.setdefault(k,{'full':[],'adaptive':[]})
        for alias,t in time.items():ms[alias].append(t)
    atomic(a.out,dict(route='exact_divergence_lipschitz_gate',cohorts=C,cpu_median_ms={k:{q:round(median(y),6) for q,y in v.items()} for k,v in M.items()},
       limits='Cheap path only accepted when a rational witness violates the bound or all sufficiently subdivided Bernstein boxes prove it. Queries that cannot be settled cheaply fall back to exact roots. CPU times include full decision path equally; initial requested K generation not timed. Synthetic paired comparisons, not deployment performance.'))
if __name__=='__main__':main()
