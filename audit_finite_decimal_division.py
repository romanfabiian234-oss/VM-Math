"""Compare frozen learned division modes on independently exact-labeled inputs."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import resource
from time import perf_counter,process_time

import numpy as np
import torch

from audit_neural_plan_execution import arithmetic
from learned_decimal_division import HOLD
from learned_division_selector import Ranker
from learned_finite_decimal_division import divide_many

MODES=("strict","integer-tail","decimal-tail")


def fixtures():
    r=Random(693051)
    panels={}
    panels["original_in_scope_integer"]=[(str(d*q),str(d)) for d,q in
                                         [(r.randint(1,100),r.randint(1,899999)) for _ in range(80)]]
    panels["small_finite_integer"]=[(str(r.randrange(1,999999)),str(d)) for d in (2,4,5,8,10,20,25,40,50,100)
                                     for _ in range(8)]
    panels["held_divisors_long"]=[(str(r.randrange(10000000,99999999)),str(d)) for d in sorted(HOLD) for _ in range(6)]
    panels["longer_or_repeating"]=[(str(r.randrange(1,1000)*d+1),str(d)) for d in (3,7,9,11,17,64,81,97)
                                    for _ in range(10)]
    def text(s,k):
        s=str(s).zfill(k+1)
        return s if k==0 else s[:-k]+"."+s[-k:]
    panels["aligned_decimal_operands"]=[(text(r.randrange(1,5000),sa),text(d,sb))
        for sa,sb in ((1,0),(0,1),(1,1),(2,2),(3,1),(2,3),(3,3))
        for d in (2,4,5,8,10,20,25,50)]
    panels["edges"]=[("0","1"),("0.000","0.001"),("3","0"),("-3","4"),("1.2345","0.1"),
                     ("7","101"),("99999999","0.001"),("100.0","10.00")]
    return panels


def reference(a,b):
    try:
        v=Fraction(a)/Fraction(b)
    except (ValueError,ZeroDivisionError):
        return None
    return v if v>=0 and not a.startswith("-") and not b.startswith("-") else None


def run(a):
    torch.set_num_threads(a.threads)
    t0,cpu=perf_counter(),process_time()
    inputs=fixtures()
    core=arithmetic(a.arithmetic)
    divider=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("incorrect arithmetic checkpoint")
        divider.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    scores={}
    for f,rows in inputs.items():
        y=[reference(*x) for x in rows]
        arms={}
        strict=None
        for mode in MODES:
            tick=perf_counter()
            found=divide_many(divider,core,rows,mode=mode)
            stats=Counter(s for s,_ in found)
            elapsed=perf_counter()-tick
            numeric=[Fraction(x) if x is not None else None for _,x in found]
            good=sum(n is not None and n==z for n,z in zip(numeric,y,strict=True))
            bad=stats["finished"]-good
            if strict is None:
                strict=numeric
            preserved=sum(a is not None and a==b for a,b in zip(strict,numeric,strict=True))
            arms[mode]=dict(correct=good,wrong_accepted=bad,declined=len(y)-stats["finished"],
                            preserved_strict_predictions=preserved,status=dict(stats),wall_seconds=elapsed)
        scores[f]=dict(rows=len(rows),results=arms)
    return dict(input_sha256=sha256(json.dumps(inputs,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
                operation_label="offline evaluation; run_digits provides all quotient/remainder digits",
                max_fraction_places=3,models_unchanged=True,results=scores,
                wall_seconds=perf_counter()-t0,cpu_seconds=process_time()-cpu,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                checkpoints={"arithmetic":sha256(a.arithmetic.read_bytes()).hexdigest(),
                             "division":sha256(a.division.read_bytes()).hexdigest()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2,sort_keys=True))
