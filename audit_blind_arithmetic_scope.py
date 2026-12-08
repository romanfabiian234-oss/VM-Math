"""Offline bottleneck audit: exact labels/plans are never used for model answers."""
import argparse
import ast
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from audit_blind_arithmetic import OPS
from audit_constant_planner_external import evaluate
from audit_neural_plan_execution import arithmetic
from batched_neural_math import replay_all
from learned_division_selector import Ranker
from learned_trace_planner import LIMIT
from neural_trace_corpus import mentions
from train_constant_planner import CORE


def gold(expr, observed):
    steps,domains=[],[]
    def rec(node):
        if isinstance(node,ast.Constant):
            value=Fraction(ast.get_source_segment(expr,node))
            return observed.index(value),value
        if not isinstance(node,ast.BinOp) or type(node.op) not in OPS:
            raise ValueError("invalid sealed reference")
        a,x=rec(node.left)
        b,y=rec(node.right)
        op,fn=OPS[type(node.op)]
        v=fn(x,y)
        domain=("fractional_operand" if x.denominator!=1 or y.denominator!=1 else
                "negative_operand" if min(x,y)<0 else
                "operand_out_of_range" if max(x,y)>=10**8 else
                "divisor_out_of_range" if op==3 and not 1<=y<=100 else
                "nonintegral_quotient" if op==3 and v.denominator!=1 else
                "negative_result" if v<0 else
                "result_out_of_range" if v>=10**8 else "integer_in_scope")
        pos=CORE+len(steps)
        steps.append((op,a,b))
        domains.append(domain)
        return pos,v
    final=rec(ast.parse(expr,mode="eval").body)[1]
    if not 2<=len(steps)<LIMIT:
        raise ValueError("outside program size")
    return steps+[(4,0,0)]*(LIMIT-len(steps)),final,domains


def run(a):
    start=time.perf_counter()
    torch.set_num_threads(a.threads)
    raw=a.panel.read_bytes()
    if sha256(raw).hexdigest()!=a.seal_sha256:
        raise ValueError("unexpected blind seal")
    rows=json.loads(raw)
    sources={}
    manifest=json.loads(a.source_manifest.read_text())
    if manifest["panel_sha256"]!=a.seal_sha256:
        raise ValueError("mismatched source manifest")
    for p in a.shards:
        b=p.read_bytes()
        if manifest["shards"].get(p.name)!=sha256(b).hexdigest():
            raise ValueError("author file mismatched")
        for r in json.loads(b):
            if r["id"] in sources:
                raise ValueError("duplicate author row")
            sources[r["id"]]=r
    plans,nums,expected=[],[],[]
    scope=Counter()
    per_family={}
    for row in rows:
        original=sources[row["id"]]
        if original["question"]!=row["question"]:
            raise ValueError("corrupted question")
        observed=[v for _,v in mentions(row["question"],words=True)]
        p,y,d=gold(original["expr"],observed)
        if y!=Fraction(row["answer"].removeprefix("#### ")):
            raise ValueError("inconsistent checked answer")
        reason=next((x for x in d if x!="integer_in_scope"),"integer_in_scope")
        scope[reason]+=1
        per_family.setdefault(row["family"],Counter())[reason]+=1
        expected.append(y)
        nums.append(observed)
        plans.append(p)
    exact=replay_all(plans,nums,[],CORE,None,None)
    if exact!=[("finished",v) for v in expected]:
        raise ValueError("exact replay disagrees with the references")
    c=arithmetic(a.arithmetic)
    d=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("unexpected arithmetic companion")
        d.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    replayed=replay_all(plans,nums,[],CORE,c,d,cache={})
    status=Counter(s for s,_ in replayed)
    right=[r["id"] for r,(s,v),gold_target in zip(rows,replayed,expected,strict=True)
           if s=="finished" and v==gold_target]
    predictions=[]
    for w in a.weights:
        m=evaluate(w,rows,c,d,offline=True,with_indices=True,batch_size=48)
        predictions.append(dict(seed=m["config"]["seed"],mode=m["config"].get("paired_replay","original"),
                                weights_sha256=m["weights_sha256"],counters=m["counters"],
                                exact_arithmetic_verified_ids=[rows[i]["id"] for i in m["verified_indices"]["offline_verify"]]))
    return dict(panel_sha256=a.seal_sha256,questions=len(rows),given_exact_plan_correct=len(expected),
                given_plan_neural_arithmetic_correct=len(right),given_plan_neural_status=status,
                given_plan_neural_correct_ids=right,first_arithmetic_scope_limit=scope,by_family=per_family,
                predicted_plan_replay_diagnostic=predictions,wall_seconds=time.perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("source_manifest",type=Path)
    p.add_argument("seal_sha256")
    p.add_argument("--shards",nargs=3,type=Path,required=True)
    p.add_argument("--weights",nargs="+",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2,sort_keys=True))
