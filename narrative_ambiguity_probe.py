"""Contrast exact state sets with forced role assignment and independent bit enumeration."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from random import Random
import json
import resource
from time import perf_counter
from narrative_ambiguity import calculate,compile_story,run as read


def gold(start,pairs,observed,query):
    out=set()
    for signs in product((0,1),repeat=len(pairs)):
        x=dict(start)
        for j,((a,b,v),flip) in enumerate(zip(pairs,signs)):
            if flip:
                a,b=b,a
            x[a]-=v
            x[b]+=v
            if x[a]<0 or any(x[n]!=val for k,n,val in observed if k==j):
                break
        else:
            out.add(x[query])
    return tuple(sorted(out))


def run():
    t=perf_counter()
    summary={}
    for group in ("plain","observed","dense"):
        counts=Counter()
        for seed in range(81331,81451):
            r=Random(seed)
            roster=r.sample(("eliot","nikol","carla","diego"),4)
            starts={a:Q(r.randrange(1,30)) for a in roster}
            q=r.choice(roster)
            p=[(*r.sample(roster,2),Q(r.randrange(1,13))) for _ in range(8 if group=="dense" else 5)]
            flags=[] if group=="plain" else [(2,r.choice(roster),Q(r.randrange(1,40)))]
            if group=="dense":
                flags.append((6,r.choice(roster),Q(r.randrange(1,40))))
            lines=[f"{a} started with {v} grams" for a,v in starts.items()]
            for j,(a,b,v) in enumerate(p):
                lines.append(f"One of {a} and {b} gave {v} grams to the other")
                for k,n,val in flags:
                    if k==j:
                        lines.append(f"At review, {n} held {val} grams")
            story=". ".join(lines)+"."
            question=f"What is the final amount for {q} in grams?"
            expected=gold(starts,p,flags,q)
            got=read(story,question)
            assert got.values==expected
            assert got.status==("inconsistent" if not expected else
                                "proved" if len(expected)==1 else "ambiguous")
            pick=calculate(*compile_story(story,question),greedy=True)
            counts[got.status]+=1
            counts["greedy_wrong_unique"]+=pick.status=="proved" and got.status!="proved"
            counts["greedy_missing_possible"]+=not pick.values and bool(expected)
            counts["visits"]+=got.visits
            counts["max_states"]=max(counts["max_states"],got.peak_states)
        summary[group]=counts
    return {"panels":summary,"wall_s":perf_counter()-t,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
