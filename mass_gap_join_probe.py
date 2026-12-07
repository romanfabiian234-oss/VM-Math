"""Compare forward state expansion and joint anchoring on middle-point queries."""
from collections import Counter
import json
from random import Random
import resource
from time import perf_counter
from mass_gap import possible,intersect_anchored


def run():
    cases=Counter()
    times=Counter()
    for seed in range(49912,50112):
        r=Random(seed)
        n=2+seed%10
        start,end=r.randrange(40),r.randrange(40)
        gaps=tuple(r.randrange(17) for _ in range(n))
        q=r.randrange(n+1)
        t=perf_counter()
        reference=possible(start,gaps,[(n,end)],position=q)
        times["forward"]+=perf_counter()-t
        t=perf_counter()
        got=intersect_anchored(start,end,gaps,at=q)
        times["join"]+=perf_counter()-t
        assert (got.status,got.values)==(reference.status,reference.values)
        cases[got.status]+=1
        cases["forward_visits"]+=reference.visits
        cases["join_visits"]+=got.visits
    perf={}
    for n in (16,18,20):
        g=tuple(1<<i for i in range(n))
        start=1<<24
        end=start+sum(g)
        q=n//2
        t=perf_counter()
        full=possible(start,g,[(n,end)],position=q,max_states=2048)
        before=perf_counter()-t
        t=perf_counter()
        a=intersect_anchored(start,end,g,at=q,max_states=2048)
        after=perf_counter()-t
        assert a.values==(start+sum(g[:q]),)
        perf[n]={"forward":full.status,"join":a.status,"forward_visits":full.visits,
                 "join_visits":a.visits,"forward_seconds":before,"join_seconds":after}
    return {"counts":cases,"seconds":times,"stress":perf,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
