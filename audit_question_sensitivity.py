"""Frozen neural evaluation on SVAMP and a matched question-reading ablation."""
import argparse
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import time
import numpy as np
import torch

from audit_constant_planner_external import evaluate
from audit_neural_plan_execution import arithmetic
from learned_division_selector import Ranker
from neural_trace_corpus import mentions


EXPECTED="5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e"


def source(path):
    b=path.read_bytes()
    if len(b)>900000 or sha256(b).hexdigest()!=EXPECTED:
        raise ValueError("unexpected SVAMP data snapshot")
    raw=json.loads(b,parse_float=Decimal)
    if not isinstance(raw,list) or len(raw)!=1000:
        raise ValueError("wrong challenge shape")
    return raw


def audit(a):
    raw=source(a.svamp)
    normal=[]
    reduced=[]
    groups=defaultdict(list)
    matched=set()
    for j,r in enumerate(raw):
        body,ask=r["Body"],r["Question"]
        if not isinstance(body,str) or not isinstance(ask,str) or len(body)+len(ask)>1200:
            raise ValueError("outside known SVAMP row structure")
        num=r["Answer"]
        if type(num) not in (int,Decimal):
            raise ValueError("unexpected answer type")
        label="#### "+format(num,'f') if isinstance(num,Decimal) else "#### "+str(num)
        normal.append(dict(question=body+" "+ask,answer=label))
        reduced.append(dict(question=body+" What is the answer?",answer=label))
        if not mentions(ask,words=True):
            matched.add(j)
        groups[" ".join(body.strip().split())].append(j)
    # Report coverage only when the identical-story group really changes the answer.
    contrast=[q for q in groups.values() if len(q)>1 and len({normal[k]["answer"] for k in q})>1]
    core=arithmetic(a.arithmetic)
    net=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        meta=json.loads(str(z["metadata"]))
        if meta["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong arithmetic model")
        net.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    start=time.perf_counter()
    models=[]
    first=None
    cache={}
    for p in a.weights:
        full=evaluate(p,normal,core,net,with_indices=True,arith_cache=cache)
        no=evaluate(p,reduced,core,net,with_indices=True,arith_cache=cache)
        u=set(full.pop("verified_indices")["neural"])
        v=set(no.pop("verified_indices")["neural"])
        if first is None:
            first=u
        from neural_paired_metrics import paired_changes
        models.append(dict(file=p.name,full=full,no_question=no,paired_against_first=paired_changes(first,u),matched=dict(
           n=len(matched),full=len(u&matched),no_question=len(v&matched),
           gained_with_question=len((u-v)&matched),lost_with_question=len((v-u)&matched)),
           identical_body_all_correct=sum(set(g)<=u for g in contrast)))
    return dict(source_sha256=EXPECTED,full_rows=len(raw),identical_body_contrast_groups=len(contrast),
                models=models,wall_seconds=time.perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("svamp",type=Path)
    p.add_argument("weights",nargs="+",type=Path)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    print(json.dumps(audit(a),indent=2))
