"""Sealed same-numbers/different-operation diagnostic; no answers enter inference."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch

from audit_aggregate_width import Deny,key
from audit_blind_arithmetic import expression,previous
from audit_blind_arithmetic_scope import gold
from audit_constant_planner_external import evaluate,load_checkpoint
from audit_cross_op_pilot import predict
from audit_neural_plan_execution import arithmetic
from audit_rationale_blind import data_for
from batched_neural_math import replay_all
from learned_division_selector import Ranker
from neural_trace_corpus import mentions
from train_constant_planner import CORE


PIN="8f95d87511098edd51486bbe58e4a599ca32394610d05123bb6eb1bc774d56a8"


def load(panel,prior):
    raw=panel.read_bytes()
    if sha256(raw).hexdigest()!=PIN: raise ValueError("panel does not match sealed content")
    data=json.loads(raw)
    if len(data)!=12: raise ValueError("wrong number of pairs")
    seen=Deny(())
    out=[]
    for row in data:
        buf=[]
        for j,(question,expr,y) in enumerate(row["variants"]):
            q=f'{row["story"]} {question}'
            k=key(q)
            if prior.reason(k) or seen.reason(k):
                raise ValueError("pair overlaps with other source story")
            literals=[x for _,x in mentions(q,words=True)]
            n,used,ops=expression(expr)
            if n!=Fraction(y) or not (0<n<=1000) or len(literals)!=3 or len(set(literals))!=3 or (
                    set(used)!=set(literals) or len(ops)!=2):
                raise ValueError("scope or arithmetic error")
            plan,v,sc=gold(expr,literals)
            if v!=n or sc!=["integer_in_scope"]*2:
                raise ValueError("reference outside scope")
            buf.append(dict(id=f'{row["id"]}-{j}',question=q,answer=f"#### {n}",
                            plan=plan,visible=literals,domain=row["domain"]))
        a,b=buf
        if a["visible"]!=b["visible"] or a["plan"][0][1:]!=b["plan"][0][1:] or a["plan"][0][0]==b["plan"][0][0] or a["answer"]==b["answer"]:
            raise ValueError("not a matched change to the first action")
        for record in buf: seen.add(key(record["question"]))
        out.extend(buf)
    if len({row["domain"] for row in out})!=4:
        raise ValueError("wrong domain coverage")
    return out


def both(ids,n):
    return sum(j in ids and j+1 in ids for j in range(0,n,2))


def run(a):
    torch.set_num_threads(a.threads)
    start,cpu=perf_counter(),process_time()
    prior=Deny(previous(a.gsm,a.svamp,a.asdiv,a.aggregate,a.prior_pairs))
    rows=load(a.panel,prior)
    core=arithmetic(a.arithmetic)
    div=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong arithmetic pair")
        div.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    ref=[Fraction(r["answer"].removeprefix("#### ")) for r in rows]
    known=replay_all([r["plan"] for r in rows],[r["visible"] for r in rows],[],CORE,core,div)
    given={i for i,((tag,n),v) in enumerate(zip(known,ref,strict=True)) if tag=="finished" and n==v}
    qs=[dict(question=r["question"],answer=r["answer"]) for r in rows]
    cache={}
    scores={}
    for path in a.weights:
        obj=load_checkpoint(path)
        net,v,cfg=obj
        tag=f'{cfg["seed"]}:{cfg.get("cross_op_contrast","baseline")}'
        if tag in scores: raise ValueError("duplicate weights tag")
        o=evaluate(path,qs,core,div,offline=False,with_indices=True,arith_cache=cache,loaded=obj)
        right=set(o["verified_indices"]["neural"])
        first,whole,error=predict(net,data_for(v,rows))
        ids=lambda s:[rows[i]["id"] for i in sorted(s)]
        scores[tag]=dict(weights_sha256=o["weights_sha256"],answer_counts=o["counters"]["neural"],
                         answer_ids=ids(right),first_action_ids=ids(first),full_program_ids=ids(whole),
                         full_answer_pairs=both(right,len(rows)),first_action_pairs=both(first,len(rows)),
                         full_program_pairs=both(whole,len(rows)),departures=error)
    return dict(weights=scores,rows=len(rows),seal_sha256=PIN,checked_prior_unique_keys=len(prior.exact),
                given_reference_neural_correct=len(given),given_reference_neural_pairs=both(given,len(rows)),
                reference_neural_scope=Counter(tag for tag,_ in known),
                wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("gsm","svamp","asdiv","aggregate"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--panel",type=Path,default=Path("data/neurally_sealed_relations.json"))
    p.add_argument("--prior-pairs",nargs=3,type=Path,required=True)
    p.add_argument("--weights",nargs="+",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
