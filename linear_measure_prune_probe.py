"""Structural invariance and matched resource comparison of two exact searches."""
from collections import Counter
import json
from random import Random
import resource
from time import perf_counter
from linear_measure import Measurement,choose,choose_pruned
from linear_measure_probe import case


def run():
    report={}
    for fam in ("difference","chain","known-quotient","unavailable","mixed",
                "proportional","late-pivot","noisy-sparse"):
        dt=Counter()
        cf=Counter()
        for s in range(8330,8354):
            if fam in ("proportional","late-pivot","noisy-sparse"):
                rng=Random(s)
                if fam=="proportional":
                    known,target=({7:1},),{0:1,1:1}
                    m=[Measurement({0:2*x},2+x) for x in range(1,6)]
                    m +=[Measurement({1:-3*x,7:4*x},4+x) for x in range(1,6)]
                elif fam=="late-pivot":
                    known,target=(),{0:1}
                    m=[Measurement({j:1},1) for j in range(1,10)]
                    m.extend([Measurement({0:1,11:1},4),Measurement({11:1},4)])
                else:
                    known,target=({10:1,11:1},),{2:1,3:-1,4:1}
                    m=[Measurement({k:rng.choice((-2,-1,1,2)) for k in
                                    rng.sample(range(10),3)},rng.randrange(1,7)) for _ in range(10)]
                rng.shuffle(m)
                n=12
            else:
                known,target,m,_=case(s,fam)
                n=7
            found={}
            for k in ("original","pruned") if s%2 else ("pruned","original"):
                t=perf_counter()
                p=choose(n,known,target,m) if k=="original" else choose_pruned(n,known,target,m)
                dt[k]+=perf_counter()-t
                cf[k+"_visits"]+=p.visits
                found[k]=(p.status,p.cost)
            assert found["original"]==found["pruned"]
            cf["matched"]+=1
        report[fam]={"timings":dt,"counts":cf}
    return {"panels":report,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
