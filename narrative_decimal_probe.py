"""Representation invariance of integer/fraction/decimal amounts, plus malformed pairs."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from narrative_window import timed,plain_with_scope
from narrative_ground import strict


def enc(k,form):
    if form=="decimal":
        return f"{k//100}.{k%100:02d}"
    return str(Q(k,100))


def run():
    m=Counter()
    t=perf_counter()
    for seed in range(10901,11141):
        r=Random(seed)
        a,b,c=(r.randrange(10,120) for _ in range(3))
        base=1000
        role=seed%2==0
        actor,other=("ellis","arjun") if role else ("arjun","ellis")
        dim=("dollars","cents") if seed%3 else ("kilograms","grams")
        u,v=dim
        ratio=100 if u=="dollars" else 1000
        false_after=f"After the question's closing time, {actor} received {c} {u}."
        q=f"What is the final amount for {actor} in {v}?"
        g=(Q(base+a-b,100))*ratio
        for fmt in ("decimal","fraction"):
            x,y,start=(enc(i,fmt) for i in (a,b,base))
            p=f"{actor} started with {start} {u}. {actor} received {x} {u}. {actor} gave {other} {y} {u}."
            assert strict(p,q)==g
            assert plain_with_scope(p+" "+false_after,q)==g
            w=(f"On day 0, {actor} started with {start} {u}. "
               f"On day 3, {actor} gave {other} {y} {u}. "
               f"On day 1, {actor} received {x} {u}.")
            tq=f"What is the amount for {actor} in {v} at the end of day 3?"
            assert timed(w,tq).amount==g
            m[fmt]+=3
        neg=f"{actor} started with 10 {u}. {actor} paid 1..01 {u}."
        assert strict(neg,q) is None
        m["malformed_refusals"]+=1
    return {"counts":m,"wall_s":perf_counter()-t,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
