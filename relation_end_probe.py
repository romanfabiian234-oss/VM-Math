"""Populate anchor, comparison and question exclusively from three text strings."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from relation_binder import answer_composed


def run():
    start=perf_counter()
    stats=Counter()
    for seed in range(97001,97481):
        rng=Random(seed)
        left,right=(f"item_{i}" for i in rng.sample(range(31000,32000),2))
        n=rng.randrange(1,80)
        known=rng.randrange(100,210)
        go_right=seed%3==0
        units=("g","kg")[seed%2]
        out=("kg","g")[seed%2]
        subject=left if seed%4<2 else right
        other=right if subject==left else left
        anchor,goal=(left,right) if go_right else (right,left)
        start_s=f"{anchor} weighs {known} kg ."
        question=f"weight of {goal} in {out} ?"
        val=Q(n)*(1000 if units=="kg" else 1)
        delta=val if subject==goal else -val
        polarity=1 if seed%5 else -1
        w="heavier" if polarity>0 else "lighter"
        mode=seed%8
        if mode==0:
            question=f"weight of item_99999 in {out} ?"
        if mode==1:
            sent=f"compared with {other} , {subject} weighs {w} by {n} {units} according to a rumor ."
        elif mode==2:
            sent=f"{subject} weighs {w} than {subject} by {n} {units} ."
        elif mode==3:
            sent=f"{subject} is not {w} than {other} by {n} {units} ."
        elif mode%2:
            sent=f"{subject} weighs {w} than {other} by {n} {units} ."
        else:
            sent=f"compared with {other} , {subject} weighs {w} by {n} {units} ."
        result=answer_composed(sent,start_s,question)
        expected=(Q(known*1000)+delta*polarity)/(1000 if out=="kg" else 1) if mode>=4 else None
        assert result==expected,(seed,result,expected)
        stats["correct"]+=1
        stats["refusals" if result is None else "numbers"]+=1
        if result is not None:
            flipped=sent.replace("heavier","lighter") if polarity>0 else sent.replace("lighter","heavier")
            new=answer_composed(flipped,start_s,question)
            assert new!=result
            assert (new+result)/2==Q(known*1000,1000 if out=="kg" else 1)
            stats["polarity_counterfactual"]+=1
    return {"stats":stats,"wall_s":perf_counter()-start,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
