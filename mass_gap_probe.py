"""Independent brute sign enumeration for ambiguous comparative constraints."""
from collections import Counter
from itertools import product
import json
from random import Random
import resource
from time import perf_counter
from mass_gap import possible


def run():
    stats=Counter()
    times=Counter()
    for seed in range(88103,88403):
        r=Random(seed)
        a=r.randrange(40)
        lens=2+seed%9
        gs=tuple(r.randrange(14) for _ in range(lens))
        q=r.randrange(lens+1)
        pairs=tuple((i,r.randrange(0,70)) for i in r.sample(range(1,lens+1),seed%3))
        t=perf_counter()
        vals=set()
        traces=0
        for signs in product((-1,1),repeat=lens):
            x=a
            trace=[a]
            for d,s in zip(gs,signs):
                x+=d*s
                trace.append(x)
            traces+=1
            if min(trace)>=0 and all(trace[i]==x for i,x in pairs):
                vals.add(trace[q])
        times["brute"]+=perf_counter()-t
        t=perf_counter()
        got=possible(a,gs,pairs,position=q)
        times["dynamic"]+=perf_counter()-t
        assert got.values==tuple(sorted(vals))
        assert got.status==("inconsistent" if not vals else
                            "proved" if len(vals)==1 else "ambiguous")
        stats[got.status]+=1
        stats["brute_sign_traces"]+=traces
        stats["dynamic_visits"]+=got.visits
        if pairs and set(possible(a,gs,position=q).values)>vals:
            stats["later_or_other_checkpoints_remove_some_values"]+=1
    compact=possible(80,[3]*60)
    heavy=possible(1<<22,[1<<i for i in range(20)],max_states=2048)
    assert compact.status=="ambiguous" and len(compact.values)==44
    assert heavy.status=="resource_bound" and not heavy.values
    return {"counts":stats,"seconds":times,"60-step_discrete_values":len(compact.values),
            "60-step_visits":compact.visits,"explosive_branching_status":heavy.status,
            "explosive_branching_visits":heavy.visits,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
