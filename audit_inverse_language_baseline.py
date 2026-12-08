"""Compare the frozen surface-only routes on an already exposed fixture."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import torch

from audit_adaptive_rational_input import load_stack
from experimental_neural_inverse import format_value, solve
from inverse_language_experiment import candidates, candidate_matches, signature
from train_value_support_verifier import atom
from vm_inverse_language_candidates import lexical_baseline
from vm_inverse_policy import load_policy
from vm_math_affine_neural_expression import parser_for


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    _,b,ar,*_=load_stack(a.stack,a.seed)
    p,cfg=load_policy(a.policy)
    if (cfg["seed"],cfg["arm"])!=(a.seed,"local"):raise ValueError("different frozen policy")
    syntax=parser_for(7 if a.seed==37 else 23)
    source=a.fixture.read_bytes();data=json.loads(source);counts=defaultdict(Counter);paired=defaultdict(lambda:defaultdict(list))
    start=process_time(); details=[]
    for j,row in enumerate(data):
        expected=row["status"]=="unique"
        gold=signature(row["equation"]) if expected else None
        d={}
        modes=(False,True) if j%2==0 else (True,False)
        for extended in modes:
            k="open_v2_retrospective" if extended else "closed_v1"
            t=perf_counter();out=candidates(row,extended);idx=lexical_baseline(row["text"],out)
            cc=out["candidates"];c=cc[idx] if idx is not None else None
            z=solve(c["equation"],syntax,p,b,ar,width=24) if c else {}
            val=format_value(z.get("value"));validated=z.get("status")=="unique" and z.get("forward_verified") is True
            exact=bool(expected and validated and Q(val)==Q(row["answer"]) and
                       candidate_matches(row,out,c,gold))
            m=dict(n=1,positive=int(expected),covered=int(expected and any(candidate_matches(row,out,c0,gold) for c0 in cc)),
                exact=int(exact),wrong_positive=int(expected and validated and not exact),
                invalid_accept=int(not expected and validated),refused=int(not validated),seconds=perf_counter()-t)
            counts[k].update(m)
            if expected:paired[k][row["parent"]].append(exact)
            d[k]=dict(**m,reason=out["reason"] or z.get("reason"),equation=None if c is None else c["equation"],answer=val)
        details.append(dict(id=row["id"],family=row["family"],result=d))
    a0={k:sum(len(v)==2 and all(v) for v in d.values()) for k,d in paired.items()}
    result=dict(seed=a.seed,fixture=sha256(source).hexdigest(),results=counts,both=a0,details=details,
                cpu_seconds=process_time()-start)
    atom(a.out,result);print(json.dumps((counts,a0)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    for k in ("fixture","policy","out"):p.add_argument("--"+k,type=Path,required=True)
    audit(p.parse_args())
