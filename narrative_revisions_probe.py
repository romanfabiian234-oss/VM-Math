"""Disjoint event time and observation time adversarial question contrast."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from narrative_revisions import snapshot


def run():
    counts=Counter()
    t=perf_counter()
    for i in range(90110,90350):
        rnd=Random(i)
        x,y=rnd.sample(("tegan","cristal","minh","adrian"),2)
        a,b,p,l,e=(rnd.randrange(2,12) for _ in range(5))
        base=Q(30+a)
        story=[
            f"Recorded day 0, entry a1 reports day 0: {x} started with {base} grams",
            f"Recorded day 0, entry b1 reports day 0: {y} started with {30+b} grams",
            f"Recorded day 2, entry a2 reports day 1: {y} gave {x} {p} grams",
            f"Recorded day 5, entry a3 reports day 2: {x} received {l} grams",
            f"Recorded day 7, entry a2 was voided",
            f"Recorded day 8, entry a4 reports day 4: {x} added {e} grams",
        ]
        rnd.shuffle(story)
        lines=". ".join(story)+"."
        cases=[(1,2,base+p),(2,4,base+p),(2,5,base+p+l),(2,7,base+l),(4,8,base+l+e)]
        for day,seen,gold in cases:
            q=f"How much did {x} have in grams by event day {day} using records through day {seen}?"
            got=snapshot(lines,q)
            assert got.status=="proved" and got.amount==gold,(got,gold)
            counts["exact_numeric"]+=1
        q=f"How much did {x} have in grams by event day 2 using records through day 7?"
        for add in ("Recorded day 7, entry z1 was voided",
                    f"Recorded day 6, entry a3 reports day 2: {x} added 9 grams",
                    f"Recorded day 6, entry c9 reports day 2: {x} added 9 grams"):
            assert snapshot(lines+add+".",q).status=="unsupported"
            counts["invalid_refusal"]+=1
    return {"counts":counts,"wall_s":perf_counter()-t,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
