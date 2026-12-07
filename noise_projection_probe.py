"""Exact extrema with dual bounds and witnesses; compare two algebraic methods."""
from collections import Counter
from fractions import Fraction as Q
import json
from random import Random
import resource
from time import perf_counter
from measured_range import Observation,lin_bounds
from measured_range_probe import vertices_2d
from noise_feasible import project_goal,check_projected


def run():
    bins=Counter()
    timers=Counter()
    for seed in range(45590,45890):
        r=Random(seed)
        n=2 if seed%2 else 3
        center=[Q(r.randrange(-30,31),5) for _ in range(n)]
        ms=[Observation({i:1},x,Q(1)) for i,x in enumerate(center)]
        for _ in range(7 if n==3 else 4):
            a={i:r.choice((-2,-1,0,1,2)) for i in range(n)}
            err=Q(r.randrange(1,11),8)
            base=sum(a[i]*center[i] for i in range(n))
            ms.append(Observation(a,base+(2 if seed%5==0 else -Q(1,2))*err,err))
        q={i:r.choice((-2,-1,1,2)) for i in range(n)}
        results={}
        for backend in (("project","bound") if seed%3 else ("bound","project")):
            t=perf_counter()
            results[backend]=project_goal(n,(),ms,q) if backend=="project" else lin_bounds(n,(),q,ms)
            timers[f"{backend}_d{n}"]+=perf_counter()-t
        x,b=results["project"],results["bound"]
        if x.status=="resource_bound":
            bins[f"resource_d{n}"]+=1
            continue
        assert check_projected(n,(),ms,q,x)
        bins[x.status+"_d"+str(n)]+=1
        if n==2:
            independent=vertices_2d(ms,q)
            assert independent==(x.lower,x.upper) if x.status=="projected" else independent is None
        if x.status=="projected":
            assert (x.lower,x.upper)==(b.low,b.high)
        else:
            bins["dual_bounds_not_enough"]+=b.status!="bounds_conflict"
    return {"counts":bins,"times_s":timers,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
