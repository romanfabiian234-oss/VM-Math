"""Unresolved occurrence is not equivalent to absence or presence."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from random import Random
import json
import resource
from time import perf_counter
from event_presence import compile_case,possible


def reference(start,actions,observations,who,num):
    slots=[j for j,e in enumerate(actions) if e[0]=="uncertain"]
    values=set()
    for bs in product((0,1),repeat=len(slots)):
        if num is not None and sum(bs)!=num:
            continue
        chose=dict(zip(slots,bs))
        row=dict(start)
        for j,(mode,a,b,val) in enumerate(actions):
            if mode=="confirmed" or mode=="uncertain" and chose[j]:
                row[a]-=val
                row[b]+=val
                if row[a]<0:
                    break
            if any(row[p]!=v for i,p,v in observations if i==j):
                break
        else:
            values.add(row[who])
    return tuple(sorted(values))


def run():
    t=perf_counter()
    stats={}
    names=("nadine","arlo","elise","devin")
    for mode in ("prior-only","numeric-witness","known-cardinality","combined"):
        bucket=Counter()
        for seed in range(21810,21960):
            rng=Random(seed)
            start={a:Q(rng.randrange(12,30)) for a in names}
            who=rng.choice(names)
            steps=[]
            operations=[]
            for j in range(7):
                a,b=rng.sample(names,2)
                v=Q(rng.randrange(1,11))
                tag=("uncertain","confirmed","denied","uncertain","uncertain","confirmed","uncertain")[j]
                operations.append((tag,a,b,v))
                plain=f"{a} gave {b} {v} grams"
                step={"confirmed":"It was confirmed that ","denied":
                      "It was established that the following did not happen: ",
                      "uncertain":"It is not known whether "}[tag]+plain
                steps.append(step)
            obs=[]
            if mode in ("numeric-witness","combined"):
                n=rng.choice(names)
                val=start[n]+rng.randrange(-3,4)
                obs.append((5,n,val))
                steps.insert(6,f"At review, {n} held {val} grams")
            exact=None
            if mode in ("known-cardinality","combined"):
                exact=1 if seed%3 else 2
                steps.append(f"Exactly {exact} of the unresolved occurrences happened")
            story=". ".join([f"{a} started with {v} grams" for a,v in start.items()]+steps)+"."
            q=f"What is the final amount for {who} in grams?"
            case=compile_case(story,q)
            assert case is not None
            truth=reference(start,operations,obs,who,exact)
            got=possible(*case)
            assert got.values==truth
            assert got.status==("inconsistent" if not truth else "proved" if len(truth)==1 else "ambiguous")
            bucket[got.status]+=1
            bucket["visits"]+=got.visits
            for p in ("ignored","happened"):
                naive=possible(*case,policy=p)
                bucket[p+"_wrong_exact"]+=len(naive.values)==1 and len(truth)!=1
                bucket[p+"_false_contradiction"]+=not naive.values and bool(truth)
        stats[mode]=bucket
    return {"panels":stats,"wall_s":perf_counter()-t,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
