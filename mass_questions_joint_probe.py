"""Compare exact aggregated measurement effects with explicit paths then scale."""
from collections import Counter
from fractions import Fraction as Q
import json
from random import Random
import resource
from time import perf_counter
from mass_questions import Measure,count_joint,histories,joint_stats,observation


def run():
    small=Counter()
    t=perf_counter()
    for seed in range(4019,4219):
        r=Random(seed)
        start=r.randrange(10,31)
        g=[r.randrange(9) for _ in range(9)]
        anchors=[(9,r.randrange(4,39))] if seed%3==0 else []
        q=seed%10
        m=Measure((seed//2)%10,seed%5)
        p=histories(start,g,anchors)
        got,visits=count_joint(start,g,anchors,q,m)
        expected=dict(Counter((z[q],observation(z,m)) for z in p))
        assert got==expected
        small.update(checks=1,paths=len(p),joint_entries=len(got),visits=visits)
    elapsed=perf_counter()-t
    large={}
    for length in (16,30,60):
        t=perf_counter()
        g=[Q(1)]*length
        q=length//2
        a=Q(80)
        got,vis=count_joint(a,g,(),q,Measure(q+1,3))
        assert sum(got.values())==2**length
        w,avg=joint_stats(got)
        large[length]={"history_count":sum(got.values()),"joint_entries":len(got),
                       "visits":vis,"worst_distinct":w,"mean":str(avg),
                       "wall_s":perf_counter()-t}
    too_large,limit_visits=count_joint(2**30,[2**i for i in range(24)],(),12,Measure(12,0),
                                      max_states=4096)
    assert too_large is None
    return {"small":small,"small_wall_s":elapsed,"scale":large,"limit_visits":limit_visits,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
