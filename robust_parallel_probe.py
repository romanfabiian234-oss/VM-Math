"""Independent near-duplicate readings permit direct certified pruning."""
from collections import Counter
from fractions import Fraction as Q
import json
from random import Random
import resource
from time import perf_counter
from measured_range import Observation
from robust_observations import robust


def run():
    summary={}
    for kind in ("parallel","normal","conflict-in-exact"):
        results,seconds=Counter(),Counter()
        for seed in range(41391,41411):
            r=Random(seed)
            v=[Q(r.randrange(-8,9),2) for _ in range(2)]
            p=[({0:1},v[0])] if kind=="conflict-in-exact" else []
            ms=[Observation({0:1},v[0],Q(1,5)),
                Observation({1:1},v[1],Q(1,5)),
                Observation({0:1,1:1},sum(v)+7,Q(1,5))]
            if kind in ("parallel","conflict-in-exact"):
                for i in range(1,5):
                    s=r.choice((-2,-1,1,2))
                    ms.append(Observation({0:s,1:s},s*sum(v),Q(1,5)))
                ms.append(Observation({0:2},2*v[0]+15,Q(1,5)))
            else:
                for scale in range(2,6):
                    ms.append(Observation({0:scale,1:1},scale*v[0]+v[1],Q(1,5)))
            if kind=="conflict-in-exact":
                p.append(({0:2},2*v[0]+6))
            got={}
            for method in ("proof_core","parallel_core") if seed%2 else ("parallel_core","proof_core"):
                t=perf_counter()
                a=robust(2,p,ms,{0:1,1:-1},2,pairs_first=method=="parallel_core")
                seconds[method]+=perf_counter()-t
                results[method+"_projections"]+=a.projections
                results[method+"_calls"]+=a.calls
                got[method]=(a.status,a.ranges,a.scenarios)
            assert got["proof_core"]==got["parallel_core"]
            results["compared"]+=1
        summary[kind]={"counts":results,"times_s":seconds}
    return {"panels":summary,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
