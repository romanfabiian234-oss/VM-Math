"""Bounded independent groups and elimination of balances after their last use."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from narrative_ambiguity import Step,calculate,factored
from narrative_ambiguity_probe import gold


def instance(seed,shape):
    r=Random(seed)
    groups={"chain":1,"disjoint":5,"remote-conflict":5,"connected":1}[shape]
    p=16 if shape=="chain" else 10 if shape=="connected" else 2
    parties=[f"s{n}" for n in range(p*groups)]
    anchors={a:Q(30+r.randrange(9)) for a in parties}
    steps=[Step("anchor",a,v,"mass") for a,v in anchors.items()]
    transfers=[]
    for i in range(groups):
        part=parties[i*p:(i+1)*p]
        pairs=list(zip(part,part[1:])) if shape=="chain" else (
              [tuple(r.sample(part,2)) for _ in range(12)] if shape=="connected" else
              [(part[0],part[1])]*4)
        for a,b in pairs:
            value=Q(r.randrange(1,8))
            transfers.append((a,b,value))
            steps.append(Step("either",a,value,"mass",b))
    if shape=="remote-conflict":
        steps.append(Step("observe",parties[-1],Q(1000),"mass"))
    q=parties[p-1] if shape=="chain" else parties[0]
    return steps,q,anchors,transfers


def run():
    results={}
    for shape in ("chain","disjoint","remote-conflict","connected"):
        counts,times=Counter(),Counter()
        for seed in range(51021,51031):
            steps,q,a,p=instance(seed,shape)
            guesses={}
            for mode in ("full","live","factor"):
                t=perf_counter()
                x=factored(steps,q) if mode=="factor" else calculate(steps,q,project=mode=="live")
                times[mode]+=perf_counter()-t
                guesses[mode]=x
                counts[f"{mode}_{x.status}"]+=1
                counts[mode+"_visits"]+=x.visits
                counts[mode+"_peak_states"]=max(counts[mode+"_peak_states"],x.peak_states)
            x=guesses["factor"]
            if shape=="chain":
                # The final vertex only receives or gives the very last transfer.
                verify=tuple(sorted({a[q]-p[-1][-1],a[q]+p[-1][-1]}))
                assert x.values==verify
            if shape=="remote-conflict":
                assert x.status=="inconsistent"
            elif shape=="disjoint":
                local=[t for t in p if q in t[:2]]
                assert x.values==gold(a,local,(),q)
            elif shape=="connected":
                assert x.values==gold(a,p,(),q)
            for z in guesses.values():
                if z.status!="resource_bound":
                    assert (z.status,z.values)==(x.status,x.values)
        results[shape]={"counts":counts,"times_s":times}
    return {"panels":results,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
