"""Independent checker for positive-objective Level-optimality certificates."""
import argparse
from fractions import Fraction
from math import gcd
from pathlib import Path
from random import Random
from experiment_queue import atomic
from research_dio_optimize_v470 import hybrid, unpack
from research_objective_assumption_v468 import dual, enumerate_all

def floor_ceil(q):
    if q.denominator!=1:return q.numerator//q.denominator+1
    return q.numerator

def independent_slice(n,t,a,b,p,q,z):
    """Solve congruence for x, then derive signed affine constraints with Fractions."""
    d=gcd(p,q)
    if z%d:return None
    mod=q//d
    x0=(z//d*pow(p//d,-1,mod))%mod if mod>1 else 0
    y0=(z-p*x0)//q
    dy=-(p//d)
    lo,hi=0,y0//(-dy)
    for lhs,step,cap in [(x0+y0,mod+dy,n),(a*x0+b*y0,a*mod+b*dy,t)]:
        if step>0: hi=min(hi,(cap-lhs)//step)
        elif step<0: lo=max(lo,floor_ceil(Fraction(cap-lhs,step)))
        elif lhs>cap:return None
    if lo>hi:return None
    return x0+lo*mod,y0+lo*dy,mod,dy,hi-lo+1

def verify(data,receipt):
    n,t,a,b,p,q=data
    if min(p,q,a,b)<=0 or min(n,t)<0:return False
    if set(receipt)!={'score','witnesses','dual'}:return False
    z=receipt['score'];w=receipt['witnesses'];m,j=receipt['dual']
    if type(z)!=int or type(w)!=tuple or len(w)!=5 or any(type(v)!=int for v in w):return False
    if not all(type(u) in (int,Fraction) for u in (m,j)) or min(m,j)<0:return False
    if m*a+j<p or m*b+j<q:return False
    d=gcd(p,q);upper=((m*t+j*n)//d)*d
    diff=upper-z
    # Contract proves only the bounded Level route, not fallback claims.
    if z<0 or z%d or diff<0 or diff//d>=32:return False
    if independent_slice(*data,z)!=w:return False
    return all(independent_slice(*data,z1) is None for z1 in range(z+d,upper+1,d))

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True);cli.add_argument('--threads',type=int,required=True);args=cli.parse_args()
    rng=Random(471); good=0; mutations=0; attempted=0
    for row_i in range(1850):
        n=rng.randrange(65,200);a,b=rng.choices(range(70,240),k=2);p,q=rng.choices(range(1,100),k=2)
        t=rng.randrange(n*min(a,b)//2,n*max(a,b)+1)
        data=n,t,a,b,p,q
        z,desc=hybrid(*data)
        if desc[0]!='level':continue
        attempted+=1
        _,m,j=dual(*data);w=desc[1]
        r=dict(score=z,witnesses=w,dual=(m,j))
        assert verify(data,r)
        truth,ws,_=enumerate_all(*data)
        assert truth==z and unpack(*data[:4],desc)==ws
        good+=1
        changes=[dict(score=z+gcd(p,q)),dict(witnesses=(w[0]+1,*w[1:])),dict(witnesses=(*w[:4],w[4]+1)),
                 dict(dual=(0,0)),dict(dual=(m,-1)),dict(score=float(z))]
        if w[4]>1:changes.append(dict(witnesses=(*w[:4],w[4]-1)))
        for edit in changes:
            assert not verify(data,r|edit);mutations+=1
    # Legitimate feasible-but-not-optimal claim with a mathematically sound dual.
    data=(10,24,2,3,8,10)
    r=dict(score=86,witnesses=independent_slice(*data,86),dual=(2,4))
    assert r['witnesses'] and not verify(data,r)
    assert verify(data,dict(score=88,witnesses=(6,4,5,-4,1),dual=(2,4)))
    atomic(args.out,dict(route='independent_level_certificate',trial_families=1850,
       full_valid_proofs=good,invalid_proofs_rejected=mutations+1,
       source_gated_feasible_suboptimum=86,source_valid_upper=88,
       note='Exact checking only; validates gated level route. No score or claim about natural-language policy.'))
if __name__=='__main__':main()
