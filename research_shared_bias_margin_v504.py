"""Exact partial-plan cost comparison with shared integer timing bias."""
import argparse
from pathlib import Path
from random import Random
from experiment_queue import atomic

def eval(t,c,seq):
    for p,r,d,w in seq:
        t=max(t,r)+p
        c+=w*max(0,t-d)
    return c

def breakpoints(t,seq):
    travel=0; st=0;cs=[]
    for p,r,d,w in seq:
        travel+=p;st=max(st,r)+p
        # penalty max(0, st-d, t+bias+travel-d) changes only at this breakpoint
        cs.append(max(0,st-d)+d-t-travel)
    return cs

def scan(a,b,seq1,seq2,low,high):
    # Difference of two piecewise affine monotone sums can be nonmonotone,
    # but all extrema are among union of their integer breakpoints + endpoints.
    marks={low,high,*breakpoints(a[0],seq1),*breakpoints(b[0],seq2)}
    vals=[eval(a[0]+j,a[1],seq1)-eval(b[0]+j,b[1],seq2) for j in marks if low<=j<=high]
    return min(vals),max(vals)

def separate(a,b,seq1,seq2,l,h):
    return eval(a[0]+l,a[1],seq1)-eval(b[0]+h,b[1],seq2),eval(a[0]+h,a[1],seq1)-eval(b[0]+l,b[1],seq2)

def label(x):
    l,h=x
    if l==h==0:return 0
    if h<0:return -1
    if l>0:return 1
    return None

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    rng=Random(504);ok=base=inside=total=0
    for i in range(5100):
        q=tuple((rng.randrange(1,8),rng.randrange(0,34),rng.randrange(0,45),rng.randrange(1,8)) for j in range(rng.randrange(1,6)))
        seq2=q if i%2 else q[::-1]
        x,y=[(rng.randrange(2,45),rng.randrange(0,40)) for j in range(2)]
        lo=-rng.randrange(0,min(x[0],y[0],8)+1);hi=rng.randrange(1,13)
        exact=scan(x,y,q,seq2,lo,hi)
        brute=[eval(x[0]+j,x[1],q)-eval(y[0]+j,y[1],seq2) for j in range(lo,hi+1)]
        assert exact==(min(brute),max(brute))
        total+=len(brute)
        if exact[0]<min(brute[0],brute[-1]) or exact[1]>max(brute[0],brute[-1]):inside+=1
        c=label(exact);d=label(separate(x,y,q,seq2,lo,hi))
        if c is not None:ok+=1
        if d is not None:assert c==d;base+=1
    atomic(a.out,dict(route='correlated_suffix_difference_certificate',cases=5100,integer_bias_evaluations=total,
       exact_correlated_certified=ok,independent_intervals_certified=base,interior_extrema_cases=inside,
       notes='Shared time error is a stated assumption, not learned calibration. For unrelated errors use separate intervals. No sources or weights exposed.'))
if __name__=='__main__':main()
