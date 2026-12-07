"""Know exact calibration chains; compare direct and quotient projections."""
from collections import Counter
from fractions import Fraction as Q
import json
from random import Random
import resource
from time import perf_counter
from noise_feasible import project_goal,check_projected
from measured_range import Observation
from reduce_noise import via_equalities


def run():
    report={}
    for n,outer in ((3,12),(7,12),(12,6)):
        c=Counter()
        times=Counter()
        for s in range(18100,18100+outer):
            r=Random(s)
            a,b=Q(r.randrange(10,32),2),Q(r.randrange(1,8),4)
            fixed=[]
            centers=[a,b]
            for i in range(2,n):
                val=Q(r.randrange(-6,7),2)
                fixed.append(({i:1,i-1:-1,i-2:-1},val))
                centers.append(val+centers[i-1]+centers[i-2])
            obs=[Observation({j:1},z,Q(3,4)) for j,z in enumerate(centers)]
            if s%7==0:
                obs.append(Observation({n-1:1},centers[-1]+100,Q(1,10)))
            query={n-1:1,n-2:-1}
            res={}
            for typ in ("reduced","full") if s%2 else ("full","reduced"):
                t=perf_counter()
                res[typ]=(via_equalities if typ=="reduced" else project_goal)(n,fixed,obs,query,cap=4000)
                times[typ]+=perf_counter()-t
            v,p=res["reduced"],res["full"]
            if p.status!="resource_bound":
                assert check_projected(n,fixed,obs,query,p)
                assert (p.status,p.lower,p.upper)==(v.status,v.low,v.high)
            c.update({"reduced_"+v.status:1,"full_"+p.status:1,
                      "reduced_pairs":v.visits,"full_pairs":p.visits})
        report[n]={"counts":c,"seconds":times}
    return {"panels":report,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
