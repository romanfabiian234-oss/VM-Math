"""Outcome and evidence budget on changed own synthetic unit problems."""
from collections import Counter
from fractions import Fraction as Q
import json
import random
import re
import resource
from time import perf_counter
from linear_goal import solve,verify
from typed_linear import compile_problem,run


def panel(seed):
    rng=random.Random(seed)
    a,b,c=(rng.randrange(1,91)*10 for _ in range(3))
    x,y,z=(f"bag{j}" for j in rng.sample(range(10,99),3))
    decl=[f"quantity {v} in {'kg' if j%2 else 'g'}" for j,v in enumerate((x,y,z))]
    decl += ["quantity walk in min","quantity cable in cm","quantity extra in g"]
    distractors=[f"walk = {rng.randrange(11,80)} min","cable = 1 m","extra = 3 kg"]
    caveats=[f"{x} + {y} = {Q(a+b,1000)} kg",
             f"{y} + {z} = {b+c} g",f"{z} = {Q(c,1000)} kg"]
    status=("proved","underdetermined","inconsistent","unsupported","shifted","mixed")[seed%6]
    unit="g" if rng.random()<.5 else "kg"
    div=1000 if unit=="kg" else 1
    if status=="proved":
        target=x
        answer=Q(a,div)
    elif status=="underdetermined":
        caveats.pop()
        target=x
        answer=None
    elif status=="inconsistent":
        target=x
        distractors.append("cable = 9999 mm")
        answer=None
    elif status=="unsupported":
        target=x
        distractors.append("walk = 3 kg")
        answer=None
    elif status=="shifted":
        target=f"{x} + {z}"
        caveats[0]=f"{x} + {y} = {a+b} kg"
        answer=Q(1000*(a+b)-b+c,div)
        status="proved"
    else:
        target=f"{x} + {y}"
        caveats.pop()
        answer=Q(a+b,div)
        status="proved"
    body=caveats+distractors
    rng.shuffle(body)
    decl += body+[f"find {target} in {unit}"]
    return "\n".join(decl), body, status, answer


def run_panel():
    values=Counter()
    start=perf_counter()
    for seed in range(5501,5861):
        label=seed%6
        txt, raw, status, answer=panel(seed)
        got=run(txt)
        assert got.status==status and got.value==answer,(seed,got.status,status)
        values[status]+=1
        if status!="proved":
            continue
        n,rows,q,unit,ratio=compile_problem(txt)
        uses=tuple(i for i,w in got.proof.weights if w)
        values[f"certificate_{len(uses)}_rows"] += 1
        # Controlled baseline: keep two highest direct query overlaps.
        order=sorted(range(len(rows)),key=lambda i:(-len(set(rows[i][0])&set(q)),i))
        for b in (1,2,3):
            subset=tuple(rows[i] for i in order[:b])
            guess=solve(n,subset,q)
            if guess.status=="proved" and verify(n,subset,q,guess):
                values[f"lexical_{b}_correct"] += guess.answer/ratio==answer
                values[f"lexical_{b}_incorrect"] += guess.answer/ratio!=answer
            if len(uses)<=b:
                witness_rows=tuple(rows[i] for i in uses)
                selected=solve(n,witness_rows,q)
                assert selected.status=="proved" and selected.answer/ratio==answer
                values[f"certificate_{b}_sufficient"] += 1
        if label==4:
            # Same number, switch the unit, and preserve the independently changed answer.
            line=next(l for l in raw if re.search(r" = \d+ kg$",l) and "+" in l)
            switched=run(txt.replace(line,line[:-2]+"g",1))
            assert switched.status=="proved" and switched.value!=answer
            values["same_number_change_unit_detected"]+=1
    return {"counts":values,"wall_s":perf_counter()-start,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run_panel(),indent=2))
