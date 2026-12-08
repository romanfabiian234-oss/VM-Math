"""One untouched external neural evaluation, without exposing ASDiv text."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from asdiv_candidates import ANSWER,literals,number,read
from audit_constant_planner_external import evaluate
from audit_neural_plan_execution import arithmetic
from expression_eval import Unsupported,execute,parse
from learned_division_selector import Ranker
from learned_gsm_baseline import read as gsm_read
from neural_numeric_variants import fingerprint
from neural_paired_metrics import paired_changes

PIN="ef8904068482919ac48c8eeaaf6df344b8a308ba66d048c2d4d87eab82dc4929"


def verified_rows(path,gsm):
    exclude={fingerprint(x["question"]) for tag in ("train","test") for x in gsm_read(gsm,tag)}
    counts=Counter()
    seen=set()
    result=[]
    for body,ask,answer,formula in read(path,PIN):
        counts["raw"]+=1
        m=ANSWER.fullmatch(answer)
        if not m:
            counts["non_scalar_annotation"]+=1
            continue
        try:
            expected=number(m[1])
            l,r=formula.split("=",1)
            left=parse(l)
            x,y=execute(left,Q),execute(parse(r),Q)
            inventory=literals(body,ask)
        except (Unsupported,ArithmeticError,ValueError):
            counts["unsupported_annotation"]+=1
            continue
        if x!=expected or y!=expected:
            counts["mismatch"]+=1
            continue
        counts["verified_annotation"]+=1
        if not 2<=len(inventory)<=6 or len(body)+len(ask)>1800:
            counts["out_of_scope"]+=1
            continue
        phrase=body+" "+ask
        tag=fingerprint(phrase)
        if tag in exclude:
            counts["GSM_fingerprint_overlap"]+=1
            continue
        if tag in seen:
            counts["duplicate_ASDiv_family"]+=1
            continue
        seen.add(tag)
        binary=[value for kind,value in left if kind=="binary"]
        result.append(dict(question=phrase,answer=f"#### {expected}",
                           steps=len(binary),last_op=binary[-1] if binary else "literal"))
    counts["scored"]=len(result)
    return result,counts


def run(a):
    torch.set_num_threads(a.threads)
    rows,checks=verified_rows(a.asdiv,a.gsm)
    ranking=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("incorrect neural arithmetic pair")
        ranking.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    core=arithmetic(a.arithmetic)
    start=time.perf_counter()
    used={}
    scores=[evaluate(w,rows,core,ranking,with_indices=True,arith_cache=used) for w in a.weights]
    answers=[score.pop("verified_indices")["neural"] for score in scores]
    if answers:
        groups={
            "one_operation":{i for i,row in enumerate(rows) if row["steps"]==1},
            "multiple_operations":{i for i,row in enumerate(rows) if row["steps"]>1},
        }
        for op,name in (("+","addition"),("-","subtraction"),("*","multiplication"),("/","division")):
            groups["last_"+name]={i for i,row in enumerate(rows) if row["last_op"]==op}
        for score,correct in zip(scores,answers,strict=True):
            score["paired_against_first"]=paired_changes(answers[0],correct)
            truth=set(correct)
            score["strata"]={k:{"rows":len(ids),"correct":len(ids&truth)}
                             for k,ids in groups.items()}
    return dict(source_sha256=PIN,source_filters=checks,models=scores,
                wall_seconds=time.perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("asdiv",type=Path)
    p.add_argument("gsm",type=Path)
    p.add_argument("weights",type=Path,nargs="+")
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    print(json.dumps(run(p.parse_args()),indent=2))
