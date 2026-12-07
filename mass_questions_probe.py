"""Exact target information under noiseless but optionally quantized measurements."""
from collections import Counter
import json
from fractions import Fraction as Q
from random import Random
import resource
from time import perf_counter
from mass_questions import Measure,adaptive,histories,one_question,partition,stats


def run():
    summaries={}
    for sensor in ("exact","binned","mixed-cost"):
        outcomes,times=Counter(),Counter()
        for seed in range(40170,40320):
            rng=Random(seed)
            n=rng.randrange(5,9)
            delta=[rng.randrange(1,12) for _ in range(n)]
            start=rng.randrange(7,50)
            i=rng.randrange(2,n-1)
            opts=[Measure(j,0 if sensor=="exact" else rng.randrange(3,10),
                          2 if sensor=="mixed-cost" and j%2 else 1)
                  for j in range(1,n+1) if j!=i]
            paths=histories(start,delta)
            # Every instance has some feasible target possibilities by construction.
            assert paths
            outcomes["theories"]+=1
            before=len({p[i] for p in paths})
            outcomes["baseline_distinct"]+=before
            one_opts=[m for m in opts if m.cost<=1]
            scores={}
            measures={"random":rng.choice(one_opts)}
            for tag in ("near","worst","mean","entropy"):
                measures[tag]=one_question(paths,i,one_opts,tag)
            for tag,m in measures.items():
                w,avg=stats(partition(paths,m),i)
                outcomes[tag+"_worst"]+=w
                outcomes[tag+"_mean"]+=avg
                outcomes[tag+"_uniquely_resolved"]+=w==1
                scores[tag]=w,avg
            assert scores["worst"][0]<=scores["entropy"][0]
            outcomes["worst_strictly_better_than_entropy"]+=scores["worst"][0]<scores["entropy"][0]
            res={}
            for tag,g in (("two_optimal",False),("two_greedy",True)):
                t=perf_counter()
                w,avg,first,steps=adaptive(paths,i,opts,2,greedy=g)
                times[tag]+=perf_counter()-t
                outcomes[tag+"_worst"]+=w
                outcomes[tag+"_mean"]+=avg
                outcomes[tag+"_states"]+=steps
                res[tag]=w,avg
            outcomes["lookahead_beats_greedy"]+=res["two_optimal"]<res["two_greedy"]
            assert res["two_optimal"]<=res["two_greedy"]
            exact_one=adaptive(paths,i,one_opts,1)
            assert exact_one[:2]==scores["worst"]
        summaries[sensor]={"times_s":times,
             "metrics":{k:float(v) if isinstance(v,Q) else v for k,v in outcomes.items()}}
    return {"data":summaries,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
