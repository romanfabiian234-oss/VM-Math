"""Exact typed diagnostics; no text or data copied from linked human tasks."""
import argparse
from fractions import Fraction as F
from pathlib import Path
from random import Random
from experiment_queue import atomic

def grouped(total_units,revenue,solo,bundle_price,bundle_size):
    """Unit and money equalities with nonnegative integer bundle cardinality."""
    delta=bundle_price-solo*bundle_size
    target=revenue-solo*total_units
    stop=total_units//bundle_size
    if delta==0:
        return (0,stop) if target==0 else None
    g, r=divmod(target,delta)
    return (g,g) if r==0 and 0<=g<=stop else None

def fiber(target, rate, limit, dietary_cap=None):
    """Whole tablets constrained by total equality and an optional exact cap."""
    def ceil(x): return -((-x.numerator)//x.denominator)
    cap=F(target) if dietary_cap is None else F(dietary_cap)
    lo=max(0,ceil((F(target)-cap)/rate))
    hi=min(limit,F(target)//rate)
    return (lo,hi) if lo<=hi else None

def projected(rate,limit,cap):
    """Canonical intervals for tablet grid × bounded continuous allowance."""
    # Adjacent intervals merge iff the exact continuous cap spans a tablet step.
    if cap>=rate: return [(F(0),rate*limit+cap)]
    return [(rate*i,rate*i+cap) for i in range(limit+1)]

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    cash={m:grouped(47,m,5,8,2) for m in (200,201)}
    assert cash=={200:None,201:(17,17)}
    tablet={t:fiber(F(t),F(50),8) for t in (400,800)}
    assert tablet=={400:(0,8),800:(0,8)}
    assert F('25')/50 not in range(9)  # 25 mg admissible as powder, not source tablets.
    rng=Random(465); group_checks=0; fiber_checks=0; projection_checks=0; strict_gap=0
    for _ in range(2200):
        n=rng.randrange(0,80);size=rng.randrange(1,6);solo=rng.randrange(0,12);bundle=rng.randrange(0,45)
        m=rng.choice([rng.randrange(0,750),solo*n+(bundle-solo*size)*rng.randrange(n//size+1)])
        s=[g for g in range(n//size+1) if solo*(n-size*g)+bundle*g==m]
        assert grouped(n,m,solo,bundle,size)==((s[0],s[-1]) if s else None)
        group_checks+=1
    for _ in range(800):
        rate=F(rng.randrange(1,30),rng.randrange(1,12)); cap=F(rng.randrange(0,25),rng.randrange(1,12)); limit=rng.randrange(0,14)
        intervals=projected(rate,limit,cap)
        for t in [F(rng.randrange(-10,200),rng.randrange(1,12)),rate*rng.randrange(limit+1)+cap,rate/2+cap/2]:
            feasible=[k for k in range(limit+1) if 0<=t-rate*k<=cap]
            assert fiber(t,rate,limit,cap)==((feasible[0],feasible[-1]) if feasible else None);fiber_checks+=1
            assert any(l<=t<=h for l,h in intervals)==bool(feasible);projection_checks+=1
            strict_gap+= int(0<=t<=rate*limit+cap and not feasible)
    atomic(a.out,dict(route='typed_mixed_domain',roots={
        'im_462':{'tags':['branch_feasibility','bundle_integer'], 'cash':cash},
        'im_1351':{'tags':['exact_lower_slice','exact_upper_slice','set_representation','grid_vs_continuous'], 'tablet_slices':tablet, 'powder_not_tablet_example_mg':25}},
        group_checks=group_checks,fiber_checks=fiber_checks,projection_checks=projection_checks, authored_relaxation_counterexamples=strict_gap))
if __name__=='__main__':main()
