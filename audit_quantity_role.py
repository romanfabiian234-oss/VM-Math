"""Sealed same-operation role pairs and a single inference-side residual ablation."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from audit_aggregate_width import Deny,key
from audit_blind_arithmetic import expression,previous
from audit_blind_arithmetic_scope import gold
from audit_constant_planner_external import evaluate,load_checkpoint
from audit_cross_op_pilot import predict
from audit_neural_plan_execution import arithmetic
from audit_rationale_blind import data_for
from audit_relation_pairs import both
from batched_neural_math import replay_all
from learned_division_selector import Ranker
from learned_gsm_baseline import read
from learned_trace_planner import LIMIT
from neural_trace_corpus import mentions
from train_constant_planner import CORE


PIN="0821323d2b79e0ec7bd925a318f5e76d1caf91e8e1e2d675d72d54ea6007e64d"


def load(panel,prior,*,pin=PIN,pairs=15):
    raw=panel.read_bytes()
    if sha256(raw).hexdigest()!=pin: raise ValueError("changed role panel")
    q=json.loads(raw); out=[];seen=Deny(())
    if len(q)!=pairs or len({r[0] for r in q})!=pairs: raise ValueError("role-pair count")
    for ident,body,a,b in q:
        start=[]
        for i,(query,expr,result) in enumerate((a,b)):
            text=f"{body} {query}"
            tag=key(text)
            if prior.reason(tag) or seen.reason(tag):
                raise ValueError("panel overlaps existing prompts")
            value,literals,ops=expression(expr)
            visible=[n for _,n in mentions(text,words=True)]
            if Fraction(result)!=value or any(visible.count(z)!=1 for z in set(literals)) or not 1<=len(ops)<=2:
                raise ValueError("wrong reference or ambiguous numeric literal")
            if len(ops)==1:
                step=(ops[0],*map(visible.index,literals))
                prog=[step]+[(4,0,0)]*(LIMIT-1)
            else:
                prog,v,scope=gold(expr,visible)
                if scope!=["integer_in_scope"]*2 or v!=value: raise ValueError("executor scope mismatch")
            start.append(dict(id=f"{ident}-{i}",question=text,answer=f"#### {result}",plan=prog,visible=visible,
                              label=ops,goal=tuple(literals)))
        if start[0]["label"]!=start[1]["label"] or start[0]["visible"]!=start[1]["visible"] or (
            start[0]["answer"]==start[1]["answer"] or set(start[0]["goal"])&set(start[1]["goal"])):
            raise ValueError("does not contrast disjoint referents under same operators")
        for r in start: seen.add(key(r["question"]))
        out.extend(start)
    return out,len(prior.exact)


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads);t=perf_counter()
    prev=Deny(previous(a.gsm,a.svamp,a.asdiv,a.aggregate,a.prior_pairs))
    for r in json.loads(Path("data/neurally_sealed_relations.json").read_text()):
        for q,*_ in r["variants"]: prev.add(key(f'{r["story"]} {q}'))
    panel,compared=load(a.panel,prev)
    core=arithmetic(a.arithmetic);div=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("bad arithmetic companion")
        div.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    verified=replay_all([r["plan"] for r in panel],[r["visible"] for r in panel],[],CORE,core,div)
    ndigits=sum(phase=="finished" and value==Fraction(r["answer"][5:].strip())
                for r,(phase,value) in zip(panel,verified,strict=True))
    if ndigits!=len(panel): raise ValueError("learned arithmetic did not meet sealed scope")
    gsm=read(a.gsm,"test")
    cases=[dict(question=r["question"],answer=r["answer"]) for r in panel]
    ca={};gc={};result={}
    for p in a.weights:
        net,v,c=load_checkpoint(p);route=c["quantity_context_route"]
        if c["seed"]!=a.seed or route in result:raise ValueError("wrong repeat arm set")
        opts={}
        original=float(net.span_gain.detach())
        for mode in ("learned","zeroed"):
            if mode=="zeroed":
                net.span_gain.zero_()
            y=evaluate(p,cases,core,div,offline=False,loaded=(net,v,c),with_indices=True,arith_cache=ca)
            z=evaluate(p,gsm,core,div,offline=False,loaded=(net,v,c),with_indices=True,arith_cache=gc,batch_size=64)
            first,prog,stages=predict(net,data_for(v,panel))
            ok=set(y["verified_indices"]["neural"])
            opts[mode]=dict(role=y["counters"]["neural"],correct_answer_pairs=both(ok,len(panel)),
                            exact_first=len(first),correct_first_pairs=both(first,len(panel)),exact_program=len(prog),
                            exact_program_pairs=both(prog,len(panel)),
                            valid_answer_indices=sorted(ok),gsm=z["counters"]["neural"],first_error=stages)
        result[route]=dict(weights_sha256=sha256(p.read_bytes()).hexdigest(),pre_ablation_gain=original,records=opts)
    return dict(seed=a.seed,results=result,rows=len(panel),pairs=len(panel)//2,verified_core=ndigits,
                source_hash=PIN,denied_source_fingerprints=compared,wall_seconds=perf_counter()-t,
                caveat="same model muted only at inference; this is not a matched no-adapter training experiment")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","svamp","asdiv","aggregate"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--prior-pairs",nargs=3,type=Path,required=True)
    p.add_argument("--weights",nargs=2,type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--panel",type=Path,default=Path("data/role-grounding-pairs.json"))
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
