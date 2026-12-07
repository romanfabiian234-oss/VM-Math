"""Verify numeric scope and reordering using independent bookkeeping."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from narrative_ground import strict
from narrative_ground_probe import slot
from narrative_window import plain_with_scope,timed


def run():
    c=Counter()
    start=perf_counter()
    for seed in range(81808,81928):
        for kind in ("same","after-close","hypothetical","new-ledger-space"):
            p,q,gold,_=slot(seed,kind)
            c[kind+"_strict"]=c[kind+"_strict"]+int(strict(p,q)==gold)
            c[kind+"_scoped"]=c[kind+"_scoped"]+int(plain_with_scope(p,q)==gold)
    for seed in range(19340,19580):
        rand=Random(seed)
        cutoff=1+seed%7
        amount=rand.randrange(20,150)
        x,y=rand.sample(["arjun","daria","sana","ellis"],2)
        clauses=[f"On day 0, {x} started with {amount} grams",
                 f"On day 0, {y} started with {amount*2} grams"]
        independently=Q(amount)
        for j in range(1,10):
            dep=Q(rand.randrange(1,9),2)
            if j%3==0:
                clauses.append(f"On day {j}, {y} gave {x} {dep} grams")
            elif j%3==1:
                clauses.append(f"On day {j}, {x} received {dep} grams")
            else:
                clauses.append(f"On day {j}, {x} removed {dep} grams")
            if j<=cutoff:
                independently += dep if j%3!=2 else -dep
        more=rand.choice((True,False))
        if more:
            dd=Q(rand.randrange(1,15),2)
            clauses.append(f"On day {cutoff}, {x} added {dd} grams")
            independently+=dd
        rand.shuffle(clauses)
        question=f"What is the amount for {x} in grams at the end of day {cutoff}?"
        story=". ".join(clauses)+"."
        result=timed(story,question)
        assert result.status=="proved" and result.amount==independently
        assert timed(". ".join(reversed(clauses))+".",question).amount==independently
        c["timed_numeric"]+=1
        wrong=f"On day {cutoff}, {x} may have received 3 grams."
        late=f"On day {cutoff+1}, {x} may have received 3 grams."
        assert timed(story+" "+wrong,question).status=="unsupported"
        assert timed(story+" "+late,question).amount==independently
        c["time_boundary_pairs"]+=1
    return {"counts":c,"wall_s":perf_counter()-start,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
