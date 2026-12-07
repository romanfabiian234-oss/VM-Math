"""Exact rational noise intervals vs independently enumerated vertices."""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
from random import Random
import json
import resource
from time import perf_counter
from measured_range import Observation,lin_bounds,verify_sides


def vertices_2d(ms,target):
    edges=[(m.row.get(0,0),m.row.get(1,0),m.reading+d*m.radius)
           for m in ms for d in (-1,1)]
    vals=[]
    for (a,b,c),(d,e,f) in combinations(edges,2):
        det=a*e-b*d
        if not det:
            continue
        x,y=Q(c*e-b*f,det),Q(a*f-c*d,det)
        if all(abs(m.row.get(0,0)*x+m.row.get(1,0)*y-m.reading)<=m.radius for m in ms):
            vals.append(target.get(0,0)*x+target.get(1,0)*y)
    return (min(vals),max(vals)) if vals else None


def audit():
    results=Counter()
    t=perf_counter()
    for seed in range(94291,94471):
        r=Random(seed)
        x,y=Q(r.randrange(-20,21),3),Q(r.randrange(-20,21),5)
        bank=[]
        for (a,b) in ((1,0),(0,1),(1,1),(2,-3),(1,-1)):
            a,b=r.choice((-1,1))*a,r.choice((-1,1))*b
            rad=Q(r.randrange(1,9),3)
            mid=a*x+b*y+r.choice((-1,0,1))*rad/2
            bank.append(Observation({0:a,1:b},mid,rad))
        tgt={0:r.choice((-2,-1,0,1,2)),1:r.choice((-2,-1,1,2))}
        got=lin_bounds(2,(),tgt,bank)
        exact=vertices_2d(bank,tgt)
        assert exact==(got.low,got.high)
        assert verify_sides(2,(),tgt,bank,got)
        results.update(verified=1,tried=got.visits)
        naive=lin_bounds(2,(),tgt,bank[:2])
        results["narrower_than_coordinate_box"]+=got.high-got.low < naive.high-naive.low
        results["true_point_retained"]+=got.low<=tgt[0]*x+tgt[1]*y<=got.high
    extra=(Observation({0:1},0,1),Observation({0:1},7,1))
    conflict=lin_bounds(1,(),{0:1},extra)
    assert conflict.status=="bounds_conflict" and verify_sides(1,(),{0:1},extra,conflict)
    return {"counts":results,"wall_s":perf_counter()-t,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))
