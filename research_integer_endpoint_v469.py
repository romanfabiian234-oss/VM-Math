"""Exact two-cap optimum using residue classes, with compact tied maximizers."""
import argparse
from pathlib import Path
from math import gcd
from random import Random
from time import process_time_ns
from statistics import median
from experiment_queue import atomic
from research_objective_assumption_v468 import enumerate_all, reduce

def cap_search(n,t,a,b,p,q):
    """Return max and compact witness descriptors (x0, x_stride, count, y0, y_stride, mode).
    free_y allows every feasible y for each described x; all parameters are ints.
    """
    if n<0 or t<0 or min(a,b)<=0:raise ValueError('nonnegative caps and positive coefficients required')
    stop=min(n,t//a)
    if q<=0:
        x0,end=(stop,stop) if p>0 else (0,0) if p<0 else (0,stop)
        return p*x0,[(x0,1,end-x0+1,0,0,'free_y' if q==0 else 'one_y')]
    k=b//gcd(a,b); best=None; intervals=[]
    for r in range(min(k,stop+1)):
        hi=(stop-r)//k
        # y cap min(n-r-k*j, floor((t-a*r)/b) - (a*k/b)*j).
        q1=(t-a*r)//b; dt=a*k//b
        dc=q1-(n-r); ds=k-dt
        # Use A on equality; there's one change of the active line or none.
        if ds>0:
            s=((-dc-1)//ds)+1
            blocks=[(0,min(hi,s-1),q1,dt),(max(0,s),hi,n-r,k)]
        elif ds<0:
            s=dc//(-ds)+1
            blocks=[(0,min(hi,s-1),n-r,k),(max(0,s),hi,q1,dt)]
        else: blocks=[(0,hi,q1,dt)] if dc<0 else [(0,hi,n-r,k)]
        for lo,last,intercept,slope in blocks:
            if lo>last:continue
            change=p*k-q*slope
            f,g=(last,last) if change>0 else (lo,lo) if change<0 else (lo,last)
            x=r+k*f;y=intercept-slope*f
            assert min(x,y)>=0 and x+y<=n and a*x+b*y<=t
            score=p*x+q*y
            rec=(x,k,g-f+1,y,-slope,'one_y')
            if best is None or score>best:best,intervals=score,[rec]
            elif score==best:intervals.append(rec)
    return best,intervals

def points(n,t,a,b,intervals):
    out=[]
    for x0,k,count,y0,slope,mode in intervals:
        for i in range(count):
            x=x0+k*i
            yy=range(1+min(n-x,(t-a*x)//b)) if mode=='free_y' else [y0+slope*i]
            out.extend((x,y) for y in yy)
    return sorted(out)

def runtime(fn,args,rep):
    times=[]
    for _ in range(rep):
        start=process_time_ns();out=fn(*args);times.append(process_time_ns()-start)
    return out,median(times)/1e6

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True);cli.add_argument('--threads',type=int,required=True);args=cli.parse_args()
    rng=Random(469);num=0;card=0
    for _ in range(5000):
        row=[rng.randrange(0,55),rng.randrange(0,200),*rng.choices(range(1,31),k=2),*rng.choices(range(-6,40),k=2)]
        n,t,a,b,p,q=row
        value,ws=cap_search(*row)
        truth,w0,c=enumerate_all(*row)
        assert value==truth and points(n,t,a,b,ws)==w0,(row,value,ws,truth,w0)
        num+=c;card+=len(w0)
    box=(100_000,240_000,2,3,8,10)
    (score,ws),fast=runtime(cap_search,box,9)
    (old,argmax),slow=runtime(reduce,box,5)
    assert old==score and points(*box[:4],ws)==argmax==[(60000,40000)]
    (big,wr),big_time=runtime(cap_search,(10**12,24*10**11,2,3,8,10),9)
    assert big==88*10**11 and points(10**12,24*10**11,2,3,wr)==[(6*10**11,4*10**11)]
    atomic(args.out,dict(route='affine_residue_endpoint_optimum',checked_groups=5000,bruteforce_feasible_points=num,tied_witness_checks=card,scale_100k={'score':score,'exact_optima':argmax,'residue_cpu_ms':fast,'slice_cpu_ms':slow},scale_1e12={'score':big,'compact_witnesses':wr,'residue_cpu_ms':big_time},note='Author-scaled synthetic controls, not training or deployment. Complexity is O(min(n+1,b/gcd(a,b))) arithmetic groups when q>0; large coefficients can still be expensive.'))
if __name__=='__main__':main()
