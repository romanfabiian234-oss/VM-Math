"""Exact discrete affine envelopes and merge, replacing all-pairs active tests."""
import argparse
import collections
import random
import statistics
import time
from fractions import Fraction
from pathlib import Path

from experiment_queue import atomic
from research_congruence_projection_v630 import intersect
from research_congruence_bounds_v631 import floor_sum
from research_congruence_polygon_v634 import count_polygon, difference, restrict


def envelope(lines,lo,hi,lower):
    """Disjoint integer segments for max lower lines or min upper lines."""
    if not lines or any(d<=0 for a,b,d in lines):
        raise ValueError("expected nonempty lines with positive denominators")
    sign=1 if lower else -1
    unique={}
    for a,b,d in lines:
        key=Fraction(sign*a,d)
        val=Fraction(sign*b,d)
        if key not in unique or val>unique[key][0]:
            unique[key]=(val,(sign*a,sign*b,d))
    hull=[]
    for _,(_,line) in sorted(unique.items()):
        start=lo
        while hull:
            old,old_start=hull[-1]
            A,B=difference(line,old)
            assert A>0
            start=-(B//A)
            if start>old_start:
                break
            hull.pop()
        if not hull:
            start=lo
        hull.append((line,start))
    segs=[]
    for i,((a,b,d),start) in enumerate(hull):
        end=hull[i+1][1]-1 if i+1<len(hull) else hi
        if start>hi:
            break
        segs.append((start,min(end,hi),(sign*a,sign*b,d)))
    return segs


def fast_count(lattice,xlo,xhi,lower,upper):
    if not lower or not upper or any(d<=0 for a,b,d in lower+upper):
        raise ValueError("expected finite boundaries")
    if lattice is None:
        return 0,0
    r,p,s,k,q=lattice
    lo=(xlo-r+p-1)//p
    hi=(xhi-r)//p
    if lo>hi:
        return 0,0
    lb=envelope([(a*p,a*r+b,d) for a,b,d in lower],lo,hi,True)
    ub=envelope([(a*p,a*r+b,d) for a,b,d in upper],lo,hi,False)
    i=j=total=0
    while i<len(lb) and j<len(ub):
        left,right,bot=lb[i]
        u,v,top=ub[j]
        A,B=difference(top,bot)
        L,H=restrict(max(left,u),min(right,v),A,B)
        if L<=H:
            n=H-L+1
            a,b,d=top
            A,B,D=bot
            total+=n+floor_sum(n,d*q,a-d*k,(a-d*k)*L+b-d*s)+floor_sum(n,D*q,D*k-A,(D*k-A)*L+D*s-B)
        i+=right<=v
        j+=v<=right
    return total,len(lb)+len(ub)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    rng=random.Random(23874)
    count=collections.Counter()
    for _ in range(2150):
        x0,x1=sorted(rng.sample(range(-80,81),2))
        bounds=[]
        for s in (1,-1):
            lines=[(rng.randint(-9,9),rng.randint(-100,100),rng.randint(1,7)) for j in range(rng.randint(1,8))]
            a,b,d=rng.choice(lines)
            lines.extend([(a*2,b*2,d*2),(a,d*s+b,d)])
            bounds.append(lines)
            exact=[(x,(max if s==1 else min)(Fraction(a*x+b,d) for a,b,d in lines))
                   for x in range(x0,x1+1)]
            truth=[(x,Fraction(a*x+b,d))
                   for lo,hi,(a,b,d) in envelope(lines,x0,x1,s==1) for x in range(lo,hi+1)]
            assert truth==exact
            count["envelope_integer_columns"]+=len(exact)
        rows=[(rng.randint(-9,9),rng.randint(-9,9),rng.randint(-16,16),rng.randint(1,33))
              for _ in range(rng.randrange(5))]
        L=intersect(rows)
        v,segments=fast_count(L,x0,x1,*bounds)
        assert v==count_polygon(L,x0,x1,*bounds)
        count["paired_counts"]+=1
    # Every tangent active over a distinct broad interval. No all-equal shortcut.
    n=480
    lower=[(2*i,-100*i*i,1) for i in range(n)]
    upper=[(-2*i,100*i*i+2*100*n*n,1) for i in range(n)]
    L=intersect([(119,-1,31,1009)])
    bounds=(L,0,100*(n-1),lower,upper)
    old=[]
    new=[]
    for _ in range(7):
        start=time.process_time_ns()
        a=count_polygon(*bounds)
        mid=time.process_time_ns()
        b,segments=fast_count(*bounds)
        end=time.process_time_ns()
        assert a==b
        old.append(mid-start)
        new.append(end-mid)
    assert segments==2*n
    atomic(args.out,dict(route="exact_discrete_envelope_acceleration_not_language",
        checks=dict(count),lines=2*n,active_segments=segments,repeats=7,exact_count=a,
        all_pairs_process_ns_median=statistics.median(old),
        hull_merge_process_ns_median=statistics.median(new)))
if __name__=="__main__":
    main()
