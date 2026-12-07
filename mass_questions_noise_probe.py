"""Distinguish quantization from budgeted overlap and audit adaptive decisions."""
from collections import Counter
from fractions import Fraction as Q
import json
from random import Random
import resource
from time import perf_counter
from mass_questions import Measure,adaptive,histories,noise_worst,one_question


def oracle(paths,target,options,remain):
    # Deliberately independent enumeration of histories and all allowed next policies.
    k=len({p[target] for p in paths})
    options=list(options)
    best=(k,Q(k))
    if k<=1 or not remain:
        return best
    for j,m in enumerate(options):
        if m.cost>remain:
            continue
        col=[p[m.location]//m.interval for p in paths]
        b=[tuple(p for p,z in zip(paths,col) if z==v) for v in set(col)]
        branches=[oracle(p,target,options[:j]+options[j+1:],remain-m.cost) for p in b]
        candidate=(max(w for w,e in branches),sum(e*len(p) for p,(_,e) in
                                                  zip(b,branches))/len(paths))
        best=min(best,candidate)
    return best


def run():
    counts=Counter()
    for seed in range(10091,10251):
        rng=Random(seed)
        n=rng.randrange(4,8)
        target=rng.randrange(2,n-1)
        paths=histories(rng.randrange(5,25),[rng.randrange(1,10) for _ in range(n)])
        choices=tuple(Measure(i,rng.randrange(2,7),rng.randrange(1,3))
                      for i in range(1,n+1) if i!=target)
        a=one_question(paths,target,choices,"worst")
        nc=noise_worst(paths,a,target,1)
        # No distribution of noise is assumed; optimize the maximum over reports.
        b=min(choices,key=lambda m:(noise_worst(paths,m,target,1),m.cost,m))
        rc=noise_worst(paths,b,target,1)
        noiseless=noise_worst(paths,a,target,0)
        assert rc<=nc and noiseless<=nc
        assert oracle(paths,target,choices,2)==adaptive(paths,target,choices,2)[:2]
        counts.update(cases=1,nominal_assumption_worst=noiseless,
                      nominal_measured_worst=nc,robust_measured_worst=rc,
                      damage_from_noise=int(nc>noiseless),
                      robust_strictly_improved=int(rc<nc),
                      lookahead_oracle_match=1)
    return {"counts":counts,"peak_rss_kib":
                      resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    t=perf_counter()
    a=run()
    a["wall_s"]=perf_counter()-t
    print(json.dumps(a,indent=2))
