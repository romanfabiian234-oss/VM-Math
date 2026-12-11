"""Certified comparison under explicit latent state uncertainty bounds."""
import argparse
from itertools import product
from pathlib import Path
from random import Random
from experiment_queue import atomic

def score(t,c,suffix):
    p,r,d,w=suffix
    return c+w*max(0,max(t,r)+p-d)

def score_box(b,sfx):
    lo,hi,cl,ch=b
    if min(lo,cl)<0 or lo>hi or cl>ch:raise ValueError
    return score(lo,cl,sfx),score(hi,ch,sfx)

def decide(a,b):
    if a[1]<b[0]:return -1
    if b[1]<a[0]:return 1
    if a[0]==a[1]==b[0]==b[1]:return 0
    return None

def weaker(box,sfx):
    lo,hi,cl,ch=box
    m=(lo+hi)//2;t=(cl+ch)//2;w=sfx[3]
    x=score(m,t,sfx)
    radius=w*max(m-lo,hi-m)+max(t-cl,ch-t)
    return x-radius,x+radius

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    rng=Random(503);verified=0;states=0;safe=0;old=0;extra=0;extras_tied=0
    for _ in range(4800):
        p=rng.randrange(1,8);r=rng.randrange(0,25);d=rng.randrange(0,36);w=rng.randrange(1,9)
        suf=(p,r,d,w)
        A,B=[(l,l+rng.randrange(0,6),c,c+rng.randrange(0,6))
             for l,c in (rng.choices(range(0,33),k=2),rng.choices(range(0,33),k=2))]
        E1,E2=score_box(A,suf),score_box(B,suf)
        f=decide(E1,E2);g=decide(weaker(A,suf),weaker(B,suf))
        dif=set()
        Avals={score(t,c,suf) for t,c in product(range(A[0],A[1]+1),range(A[2],A[3]+1))}
        Bvals={score(t,c,suf) for t,c in product(range(B[0],B[1]+1),range(B[2],B[3]+1))}
        assert (min(Avals),max(Avals))==E1 and (min(Bvals),max(Bvals))==E2
        for va,vb in product(Avals,Bvals):dif.add(int(va>vb)-int(va<vb));states+=1
        assert (f is not None)==(len(dif)==1)
        if f is not None:assert dif=={f};safe+=1
        if g is not None:assert dif=={g};old+=1
        if g is None and f is not None:extra+=1;extras_tied+=f==0
        verified+=1
    # Release waiting eliminates the effect of different prefix time intervals.
    assert decide(score_box((5,9,2,2),(3,12,13,4)),score_box((6,10,2,2),(3,12,13,4)))==0
    atomic(a.out,dict(route='certified_approximate_state_ordering',families=verified,comparisons=states,
       interval_certified_decisions=safe,global_lipschitz_certified=old,additional=extra,additional_ties=extras_tied,
       notes='Exact conditional on stated intervals; does not guarantee an uncalibrated model error interval. Invalid rectangles are rejected. No model fit or human benchmark score.'))
if __name__=='__main__':main()
