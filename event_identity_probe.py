"""A corrected report and an independent lookalike event must not be confused."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
from time import perf_counter
import json
import resource
from event_identity import unique_events


def run():
    out=Counter()
    start=perf_counter()
    for seed in range(70621,70821):
        r=Random(seed)
        x,y=r.sample(("milla","sona","patra","denis"),2)
        transfer=r.randrange(1,10)
        initial=r.randrange(30,80)
        if seed%2:
            anchor=f"{x} started with {initial} grams"
            q=f"What is the final amount for {x} in grams?"
            step=f"{x} gave {y} {transfer} grams"
            effect=-transfer
        else:
            anchor=f"{y} started with {initial} grams"
            q=f"What is the final amount for {y} in grams?"
            step=f"{x} gave {y} {transfer} grams"
            effect=transfer
        extra=f"{y if seed%2 else x} started with 40 grams"
        pre=f"{anchor}. {extra}. "
        first=f"Event p1 was confirmed: {step}. "
        variants=(
            ("duplicate",f"Event p1 was confirmed: {step}.",(Q(initial+effect),),"proved"),
            ("new-key",f"Event p2 was confirmed: {step}.",(Q(initial+2*effect),),"proved"),
            ("stale-rumor",f"Event p1 was unresolved: {step}.",(Q(initial+effect),),"proved"),
            ("contradiction",f"Event p1 was denied: {step}.",(),"inconsistent"),
            ("mismatched-payload",f"Event p1 was confirmed: {x} gave {y} {transfer+1} grams.",
             (),"unsupported"),
        )
        for name,tail,wanted,tag in variants:
            a=unique_events(pre+first+tail,q)
            assert (a.status,a.values)==(tag,wanted)
            naive=unique_events(pre+first+tail,q,duplicate="count-twice")
            out[name+"_correct"]+=1
            out[name+"_forced_wrong"]+=len(naive.values)==1 and naive.values!=wanted
    return {"counts":out,"wall_s":perf_counter()-start,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
