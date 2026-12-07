"""Independent two-dimensional exhaustive deletion and projection oracle."""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
import json
from random import Random
import resource
from time import perf_counter
from measured_range import Observation
from measured_range_probe import vertices_2d
from robust_observations import robust


def exact_intervals(bank,q,k):
    found=set()
    all_intervals=[]
    for deletion in combinations(range(len(bank)),k):
        a=[m for i,m in enumerate(bank) if i not in deletion]
        ran=vertices_2d(a,q)
        if ran is not None:
            found.add(sum(1<<i for i in deletion))
            all_intervals.append(ran)
    merged=[]
    for l,h in sorted(all_intervals):
        if merged and l<=merged[-1][1]:
            merged[-1]=(merged[-1][0],max(merged[-1][1],h))
        else:
            merged.append((l,h))
    return found,tuple(merged)


def run():
    stats=Counter()
    started=perf_counter()
    for s in range(74992,75052):
        rnd=Random(s)
        budget=1+s%2
        # At least one bounding strip per axis always survives the deletion budget.
        matched=1+budget
        data=[Observation({i:1},0,Q(9+j,2)) for i in (0,1) for j in range(matched)]
        for r in ({0:1,1:1},{0:2,1:-1},{0:1,1:-1}):
            data.append(Observation(r,Q(rnd.randrange(-28,29),3),Q(rnd.randrange(0,9),3)))
        q={0:rnd.choice((-2,-1,1,2)),1:rnd.choice((-2,-1,1,2))}
        exp,rs=exact_intervals(data,q,budget)
        a=robust(2,(),data,q,budget,pairs_first=True)
        assert a.status==("possible" if exp else "inconsistent")
        assert set(a.viable)==exp and a.ranges==rs
        stats.update(checked=1,inconsistent=int(not exp),possible=int(bool(exp)),
                     cases_with_disjoint_goal_ranges=int(len(rs)>1),
                     surviving_scenarios=len(exp))
    return {"counts":stats,"wall_s":perf_counter()-started,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
