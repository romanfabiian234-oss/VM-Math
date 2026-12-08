"""Matched ranked/projected atom audit with independent offline truth."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter, process_time

from audit_hidden_rule_induction_reference import v1_reference
from audit_neural_hidden_rule import split_fields
from audit_neural_hidden_rule_atoms import assess_atoms


WORK_KEYS=("top_k","model_forward_calls_per_batch","model_points_in_batch",
           "model_points_this_episode","guard_rows","heap_initial_heads",
           "full_program_expansions","candidate_pair_score_upper_bound",
           "fit_candidates","trusted_query_candidates","supported_guard_count",
           "compatible_factor_entries","demo_atom_match_checks",
           "branch_factor_admissibility_entries","distinct_arm_existence_checks",
           "query_factor_projection_entries","unknown_demo_guards","unknown_query_factors")


def integer_counter(d,key):
    if d.get(key) is None:
        return None
    v=d[key]
    if type(v) is not int or v<0:
        raise ValueError(f"invalid nonnegative integer counter: {key}")
    return v


def projection_values(d):
    ids=d.get("support_class_ids")
    if (not isinstance(ids,(list,tuple)) or len(ids)>15 or
        any(type(x) is not int or not 0<=x<15 for x in ids) or len(set(ids))!=len(ids)):
        raise ValueError("invalid projected neural support classes")
    values=tuple(sorted(x-7 for x in ids))
    if ("support_class_count" in d and d["support_class_count"]!=len(values)) or (
            "support_answers" in d and sorted(d["support_answers"])!=list(values)):
        raise ValueError("inconsistent exported projection support")
    return values


def assess_projection(rows,predictor,*,k=32,mode="model",rule_mode="projected",reference=None):
    if rule_mode not in ("ranked","projected"):
        raise ValueError("unknown inference comparator")
    ref=reference if reference is not None else v1_reference()
    captured=[]
    def spy(q, *, k):
        answer=predictor(q,k=k)
        if not isinstance(answer,dict) or not isinstance(answer.get("diagnostics"),dict):
            raise ValueError("expected inference diagnostic receipt")
        d=answer["diagnostics"]
        x=integer_counter(d,"full_program_expansions")
        if x is None or x!=len(answer["candidates"]):
            raise ValueError("actual work must match candidate receipt")
        if rule_mode=="projected" and x:
            raise ValueError("projection emitted full-program expansions")
        if rule_mode=="ranked" and x>k:
            raise ValueError("ranked receipt exceeds K")
        captured.append((q,answer))
        return answer
    result=assess_atoms(rows,spy,k=k,mode=mode,reference=ref)
    totals=Counter()
    pdiag=Counter()
    tim=Counter()
    for (q,pred),row in zip(captured,result["details"],strict=True):
        d=pred["diagnostics"]
        work={}
        for key in WORK_KEYS:
            count=integer_counter(d,key)
            if count is not None:
                work[key]=count
        totals.update(work)
        v=d.get("model_forward_cpu_seconds")
        if v is not None:
            if type(v) not in (int,float) or not isfinite(v) or not 0<=v<=row["predict_cpu_seconds"]:
                raise ValueError("invalid model CPU receipt")
            tim.update(forward_cpu_measured_episodes=1,model_forward_cpu_seconds=v)
        row["model_forward_cpu_seconds"]=v
        row["work"]=work
        if rule_mode=="projected":
            guessed=projection_values(d)
            if pred["answer"] is not None and guessed!=(pred["answer"],):
                raise ValueError("projected accepted answer is not a singleton")
            if work.get("candidate_pair_score_upper_bound",0):
                raise ValueError("projection reported pair enumeration")
            if ("demo_atom_match_checks" in work and
                work["demo_atom_match_checks"]!=len(q["demos"])*54*8):
                raise ValueError("projected demo work differs from frozen grid")
            # A coverage diagnostic only. Under permuted input, compare with
            # the shifted true support; primary still uses frozen originals.
            exact=ref.classification(q["demos"],q["query"]).possible
            gold=set(exact); chosen=set(guessed)
            pdiag.update(episodes=1,exact_set=int(chosen==gold),contains_true_set=int(gold<=chosen),
                         omitted_true_values=len(gold-chosen),extra_values=len(chosen-gold),
                         projected_classes=len(chosen),exact_classes=len(gold),
                         empty_projected=int(not chosen),singleton_projected=int(len(chosen)==1))
            row["offline_projected_signed_values"]=guessed
            row["offline_true_signed_values"]=exact
    result["work_totals"]=dict(totals)
    result["projection_diagnostic"]=dict(pdiag)
    result["prediction_timing"].update(tim)
    return result


def run(a):
    start,wall=process_time(),perf_counter()
    rows,digest,_=split_fields(a)
    import torch
    if a.decoder=="original":
        from train_neural_hidden_rule_atoms import load_model
    else:
        from train_neural_hidden_rule_ordinal_atoms import load_model
    if a.rule_mode=="projected":
        from neural_hidden_rule_atom_projection import predict
    else:
        from neural_hidden_rule_atom_inference import predict
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    model,cfg=load_model(a.weights)
    if cfg["seed"]!=a.seed:
        raise ValueError("weights seed differs from requested evaluation")
    def scored(q,k):
        receipt=[]
        pending=[]
        def enter(_,args):
            pending.append((perf_counter(),process_time()))
        def leave(_,args,value):
            x,y=pending.pop()
            receipt.append((perf_counter()-x,process_time()-y))
        h1=model.register_forward_pre_hook(enter)
        h2=model.register_forward_hook(leave)
        try: out=predict(model,[q],k=k)
        finally:
            h1.remove();h2.remove()
        if len(out)!=1 or len(receipt)!=1 or pending:
            raise ValueError("wrong episode / forward inventory")
        w,c=receipt[0]
        return {**out[0],"diagnostics":{**out[0]["diagnostics"],
                "model_forward_wall_seconds":w,"model_forward_cpu_seconds":c}}
    z=assess_projection(rows,scored,k=a.k,mode=a.mode,rule_mode=a.rule_mode)
    z.update(mode=a.mode,seed=a.seed,decoder=a.decoder,rule_mode=a.rule_mode,k=a.k,
             config=cfg,fixture_sha256=digest,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
             wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-start,
             offline_reference="scoring only; never available to neural forward or rule backend")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    temp=None
    try:
        with NamedTemporaryFile(mode="w",encoding="utf8",dir=a.out.parent,delete=False) as f:
            temp=Path(f.name);json.dump(z,f,indent=2,allow_nan=False);f.write("\n")
            f.flush();os.fsync(f.fileno())
        os.link(temp,a.out)
    finally:
        if temp is not None:temp.unlink(missing_ok=True)
    print(json.dumps({"decoder":a.decoder,"rule_mode":a.rule_mode,"mode":a.mode,
                      "complete_pairs":z["complete_pairs"],"results":z["results"]}))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--fixture",type=Path)
    p.add_argument("--fixture-sha")
    p.add_argument("--expected-rows",type=int)
    p.add_argument("--parents",type=int,default=32)
    p.add_argument("--fit-parents",type=int,default=256)
    p.add_argument("--seed",type=int,required=True,choices=(37,83))
    p.add_argument("--mode",choices=("model","permuted"),default="model")
    p.add_argument("--decoder",choices=("original","ordinal"),required=True)
    p.add_argument("--rule-mode",choices=("ranked","projected"),required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--k",type=int,choices=(1,4,16,32),default=32)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.fixture is not None and not (a.fixture_sha and a.expected_rows):
        p.error("sealed panel requires SHA and expected row count")
    run(a)
