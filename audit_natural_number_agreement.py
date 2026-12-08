"""Audit natural numeric perturbation pairs without gold-assisted inference."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from audit_constant_planner_external import evaluate,load_checkpoint
from audit_neural_plan_execution import arithmetic
from audit_rollout_error_position import matches
from audit_stop_attribution import first_departure
from learned_division_selector import Ranker
from learned_trace_planner import LIMIT
from neural_first_branch import pack
from neural_numeric_variants import corpus,fingerprint
from train_constant_planner import batch


def canonical(action):
    op,l,r=action
    if op==4:return (4,0,0)
    if op in (0,2):l,r=min(l,r),max(l,r)
    return op,l,r


def trace(value):
    out=[]
    for s in value:
        out.append(canonical(s))
        if s[0]==4:break
    return tuple(out)


@torch.inference_mode()
def run(c):
    torch.set_num_threads(c.threads);torch.set_num_interop_threads(1)
    tic,cpu=perf_counter(),process_time()
    vocab,p,scope,records=corpus(c.gsm,keep_records=True)
    if not (len(p["train"])==301 and len(p["structure"])==64):
        raise ValueError("natural-pair corpus changed")
    prev={fingerprint(x["question"]) for x in records["train"]}
    if prev.intersection(fingerprint(x["question"]) for x in records["structure"]):
        raise ValueError("numeric family overlap")
    rows=records["structure"]
    flat=[x for pair in p["structure"] for x in pair]
    if len(flat)!=len(rows):raise ValueError("misaligned evaluation")
    a=arithmetic(c.arithmetic);rank=Ranker()
    with np.load(c.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(c.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong arithmetic companion")
        rank.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    out={}
    cache={}
    for w in c.weights:
        net,vs,contract=load_checkpoint(w)
        if vs!=vocab or contract.get("triplets")!="reconciled":raise ValueError("unexpected planner")
        predictions=[]
        for j in range(0,len(flat),64):
            cases=flat[j:j+64]
            tok,pos,m,*_=batch([(x,y,[]) for x,y,_ in cases],np.arange(len(cases)))
            predictions.extend(pack(*net(tok,pos,m,LIMIT)))
        score=evaluate(w,rows,a,rank,loaded=(net,vocab,contract),offline=False,with_indices=True,arith_cache=cache)
        hits=set(score["verified_indices"]["neural"])
        count=Counter()
        for k in range(0,len(rows),2):
            old,new=predictions[k:k+2]
            go,gn=(flat[k+i][2] for i in (0,1))
            oa,na=matches(old[0],go[0]),matches(new[0],gn[0])
            d=canonical(old[0])!=canonical(new[0])
            count.update({"first_operations_disagree":old[0][0]!=new[0][0],"first_actions_disagree":d,
              "one_correct_first_despite_disagreement":d and (oa!=na),
              "different_first_both_wrong":d and not (oa or na),"same_first_both_wrong":not d and not (oa or na),
              "both_first_correct":oa and na,"original_first_correct":oa,"variant_first_correct":na,
              "trace_disagrees":trace(old)!=trace(new),
              "original_reference_exact":first_departure(old,go)[1]=="exact_stop",
              "variant_reference_exact":first_departure(new,gn)[1]=="exact_stop",
              "original_answer_correct":k in hits,"variant_answer_correct":k+1 in hits,
              "both_answer_correct":k in hits and k+1 in hits})
        out[str(contract["seed"])]=dict(weights_sha256=sha256(w.read_bytes()).hexdigest(),counts=count,
            pass_seed_gate=count["one_correct_first_despite_disagreement"]>=12)
    if set(out)!={"37","83"}:raise ValueError("two planned seeds required")
    return dict(split_scope=scope,held_pairs=64,input_families_disjoint=True,
                held_manifest_sha256=sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
                both_seeds_pass=all(x["pass_seed_gate"] for x in out.values()),results=out,
                wall_seconds=perf_counter()-tic,cpu_seconds=process_time()-cpu)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("weights",type=Path,nargs=2)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
