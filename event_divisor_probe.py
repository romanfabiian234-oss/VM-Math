"""Compare exact divisibility pruning at wide amounts and randomized ordering."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from event_presence import Flagged
from narrative_ambiguity import Step
from event_aggregate import infer,rational_weights


def run():
    data={}
    for kind in ("ascending","shuffled","mixed-divisors"):
        z,dt=Counter(),Counter()
        for s in range(46118,46148):
            r=Random(s)
            ids=list(range(22))
            if kind!="ascending":
                r.shuffle(ids)
            weights=[Q(1<<j,4) for j in ids]
            if kind=="mixed-divisors":
                weights=[w+(Q(1,3) if j%2 else 0) for j,w in enumerate(weights)]
            starts=(Q(250),Q(250),Q(250))
            steps=[Flagged(Step("anchor",a,k,"mass")) for a,k in zip("abc",starts)]
            q=[]
            for i in range(len(ids)):
                a,b=r.sample("abc",2)
                q.append((a,b,Q(r.randrange(1,7))))
            steps.extend(Flagged(Step("transfer",a,w,"mass",b),"uncertain") for a,b,w in q)
            bs=tuple(r.randrange(2) for _ in ids)
            n,bank=rational_weights(sum(w*x for w,x in zip(weights,bs)),
                                     {i+3:w for i,w in enumerate(weights)})
            ref=starts[0]+sum((w if b=="a" else -w if a=="a" else 0)*z for (a,b,w),z in zip(q,bs))
            for mode in ("range","divisor"):
                t=perf_counter()
                result=infer(steps,"a",n,weights=bank,mode=mode,cap=1024).result
                dt[mode]+=perf_counter()-t
                z[mode+"_"+result.status]+=1
                z[mode+"_work"]+=result.visits
                if result.status!="resource_bound":
                    assert ref in result.values
                    if kind!="mixed-divisors":
                        assert result.values==(ref,)
        data[kind]={"counts":z,"times_s":dt}
    return {"panels":data,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
