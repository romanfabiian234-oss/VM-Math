"""Compare global consistency certificates with independent two-dimensional vertices."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from noise_feasible import fme,verify_feasible
from measured_range import Observation,lin_bounds
from measured_range_probe import vertices_2d


def run():
    counts=Counter()
    t=perf_counter()
    for seed in range(43800,44160):
        r=Random(seed)
        ms=[Observation({0:1},0,5),Observation({1:1},0,5)]
        for _ in range(4):
            a,b=r.choice((-2,-1,0,1,2)),r.choice((-2,-1,0,1,2))
            if not a and not b:
                continue
            ms.append(Observation({0:a,1:b},r.randrange(-7,8),r.randrange(0,5)))
        result=fme(2,(),ms)
        expected=vertices_2d(ms,{0:1}) is not None
        assert result.status==("feasible" if expected else "infeasible")
        assert verify_feasible(2,(),ms,result)
        counts.update({result.status:1,"elimination_pairs":result.visits})
    # Orthogonal bad premise: target bound can be finite while the model is inconsistent.
    data=[Observation({0:1},12,1),Observation({1:1},8,1),Observation({1:1},13,1)]
    assert lin_bounds(2,(),{0:1},data).status=="outer"
    result=fme(2,(),data)
    assert result.status=="infeasible" and verify_feasible(2,(),data,result)
    counts["orthogonal_conflict"]=1
    return {"counts":counts,"run_s":perf_counter()-t,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
