"""Correlated bias plus separately bounded residual time errors."""
import argparse
from pathlib import Path
from itertools import product
from random import Random
from experiment_queue import atomic
from research_shared_bias_margin_v504 import eval,scan,label

def range_gap(a,b,seq1,seq2,bias,A,B):
    la,ua=A;lb,ub=B;l,h=bias
    # Conditional on common bias, independent residual extrema are at monotone
    # opposite endpoints. The shared bias remains in both costs.
    lower=scan((a[0]+la,a[1]),(b[0]+ub,b[1]),seq1,seq2,l,h)[0]
    upper=scan((a[0]+ua,a[1]),(b[0]+lb,b[1]),seq1,seq2,l,h)[1]
    return lower,upper

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    r=Random(505);exact=old=overconfident=0;n=0
    for _ in range(2600):
        xs=[tuple((r.randrange(1,6),r.randrange(0,30),r.randrange(0,35),r.randrange(1,7)) for j in range(r.randrange(1,5))) for k in range(2)]
        u,v=(r.randrange(5,40),r.randrange(0,20)),(r.randrange(5,40),r.randrange(0,20))
        ls,h=-r.randrange(0,4),r.randrange(0,7);da,db=(-r.randrange(0,3),r.randrange(0,3)),(-r.randrange(0,3),r.randrange(0,3))
        ga=range_gap(u,v,*xs,(ls,h),da,db)
        dif=[eval(u[0]+s+i,u[1],xs[0])-eval(v[0]+s+j,v[1],xs[1]) for s,i,j in product(range(ls,h+1), range(da[0],da[1]+1),range(db[0],db[1]+1))]
        assert ga==(min(dif),max(dif));n+=len(dif)
        y=label(ga);exact+=y is not None
        raw=(eval(u[0]+ls+da[0],u[1],xs[0])-eval(v[0]+h+db[1],v[1],xs[1]),
             eval(u[0]+h+da[1],u[1],xs[0])-eval(v[0]+ls+db[0],v[1],xs[1]))
        z=label(raw)
        if z is not None:assert z==y;old+=1
        ideal=label(scan(u,v,*xs,ls,h))
        if ideal is not None and y is None:overconfident+=1
    atomic(a.out,dict(route='shared_bias_with_independent_residual_certificate',families=2600,enumerated_realizations=n,
       mixed_certified=exact,naive_rectangles_certified=old,perfect_correlation_false_certainty_cases=overconfident,
       notes='Calibration of learned state must exist before using a shared component. Correlated and independent errors are explicit input contracts, not claimed measurement of VM-Math.'))
if __name__=='__main__':main()
