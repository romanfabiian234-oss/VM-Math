"""Independent two-sibling proof audit, plans used only for offline comparison."""
import argparse
import ast
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from audit_blind_arithmetic import expression
from audit_blind_arithmetic_scope import gold
from audit_constant_planner_external import evaluate,load_checkpoint
from audit_neural_plan_execution import arithmetic
from audit_proof_schedule import score_schedule
from audit_rationale_blind import data_for
from batched_neural_math import replay_all
from learned_division_selector import Ranker
from learned_plan_reordering import alternative
from neural_trace_corpus import mentions
from train_constant_planner import CORE


def load(a,b,seal):
    manifest=json.loads(seal.read_text())
    out=[];seen=set()
    for f in (a,b):
        raw=f.read_bytes()
        if sha256(raw).hexdigest()!=manifest["sources"][f.name]:
            raise ValueError("unsealed proof example shard")
        rr=json.loads(raw)
        if len(rr)!=5:
            raise ValueError("wrong original shard size")
        for x in rr:
            if x["id"] in seen:
                raise ValueError("repeated identity")
            seen.add(x["id"])
            if x["id"] in manifest["excluded"]:
                continue
            p=ast.parse(x["expr"],mode="eval").body
            if not (isinstance(p,ast.BinOp) and isinstance(p.left,ast.BinOp) and isinstance(p.right,ast.BinOp)):
                raise ValueError("expected sibling independent operations")
            result,used,tags=expression(x["expr"])
            values=[n for _,n in mentions(x["question"],words=True)]
            if len(tags)!=3 or len(set(used))!=4 or any(values.count(z)!=1 for z in used) or result in values or (
                result!=Fraction(x["answer"]) or result.denominator!=1 or not 0<result<=50000):
                raise ValueError("incorrect independent result provenance")
            plan,total,scope=gold(x["expr"],values)
            if result!=total or scope!=["integer_in_scope"]*3:
                raise ValueError("wrong native arithmetic scope")
            normalized=[(k,(i,),(j,)) for k,i,j in plan[:3]]
            if alternative(normalized) is None:
                raise ValueError("no alternative to the archived trace")
            out.append(dict(id=x["id"],question=x["question"],answer=f"#### {result}",
                            plan=plan,visible=values))
    if not seen.issuperset(manifest["excluded"]) or len(out)<8:
        raise ValueError("invalid or underpowered blind seal")
    return out,manifest


def run(a):
    start=time.perf_counter()
    torch.set_num_threads(a.threads)
    rows,manifest=load(a.a,a.b,a.manifest)
    core=arithmetic(a.arithmetic)
    div=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("arithmetic checkpoint mismatch")
        div.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    oracle=replay_all([r["plan"] for r in rows],[r["visible"] for r in rows],[],CORE,core,div)
    supported=sum(t=="finished" and v==Fraction(r["answer"].removeprefix("#### ")) for (t,v),r in zip(oracle,rows,strict=True))
    outs={}
    q=[dict(question=x["question"],answer=x["answer"]) for x in rows]
    cache={}
    for w in a.weights:
        obj=load_checkpoint(w)
        net,v,c=obj
        mode=c.get("proof_schedule","baseline")
        tag=f'{c["seed"]}:{mode}'
        if tag in outs:
            raise ValueError("duplicate model")
        pred=evaluate(w,q,core,div,offline=False,with_indices=True,arith_cache=cache,loaded=obj)
        outs[tag]=dict(answer=pred["counters"]["neural"],programs=score_schedule(net,data_for(v,rows)),
                      weights_sha256=pred["weights_sha256"],
                      correct_ids=[rows[j]["id"] for j in pred["verified_indices"]["neural"]])
    if set(outs)!={f"{s}:{a}" for s in (37,83) for a in ("baseline","single","marginal")}:
        raise ValueError("wrong schedule comparison set")
    return dict(rows=len(rows),with_given_verified_program=supported,seal=manifest,
                result=outs,wall_seconds=time.perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("a","b","manifest"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("weights",nargs=6,type=Path)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),sort_keys=True,indent=2))
