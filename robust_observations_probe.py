"""Outlier budgets are explicit; compare every compatible repair to a certified search."""
from collections import Counter
from fractions import Fraction as Q
import json
from random import Random
import resource
from time import perf_counter
from measured_range import Observation
from robust_observations import robust


def run():
    groups={}
    for kind in ("none","one","two","unrelated"):
        metrics,tm=Counter(),Counter()
        for seed in range(52102,52122):
            r=Random(seed)
            v=[Q(r.randrange(-35,36),4) for _ in range(3)]
            rows=[{0:1},{1:1},{2:1},{0:1,1:1},{1:1,2:-1},{0:1,2:1},{0:2,1:-1}]
            obs=[]
            for i,row in enumerate(rows):
                truth=sum(x*v[j] for j,x in row.items())
                noise=Q(r.choice((-1,0,1)),10)
                corrupt=(i==3 and kind in ("one","two") or i==1 and kind=="two")
                obs.append(Observation(row,truth+noise+(7 if corrupt else 0),Q(1,5)))
            if kind=="unrelated":
                obs.extend((Observation({2:1},v[2]+8,Q(1,5)),))
            m=2 if kind in ("two","unrelated") else 1
            q={0:1,1:-1}
            found={}
            for flag in (True,False) if seed%2 else (False,True):
                t=perf_counter()
                a=robust(3,(),obs,q,m,guided=flag)
                tm["guided" if flag else "enumerate"]+=perf_counter()-t
                metrics["guided_calls" if flag else "enumerate_calls"]+=a.calls
                found[flag]=a
            a,b=found[True],found[False]
            assert a.status==b.status=="possible"
            assert a.ranges==b.ranges and a.viable==b.viable
            assert any((lo is None or lo<=v[0]-v[1]) and (hi is None or v[0]-v[1]<=hi)
                       for lo,hi in a.ranges)
            metrics.update(matched=1,repaired_scenarios=a.scenarios,multiple_ranges=len(a.ranges)>1)
        groups[kind]={"counts":metrics,"times_s":tm}
    return {"panels":groups,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
