"""Aggregate-only SVAMP V50 evaluation on frozen raw-text neural planning."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter,process_time

import torch

from math_program_equivalence import canonical
from neural_cross_sentence_attention_v49 import collate,choose_at_depth,choose_dynamic
from neural_transfer_story import tokenize
from vm_neural_grounded_pipeline import execute_learned,load_executor

NEUTRAL_QUESTION="What is the result?"
SVAMP_SOURCE=Path("/tmp/vm-svamp-official-78e727.json")
GSM_SOURCE=Path("/tmp/vm-gsm8k-official-train-3101c7d.jsonl")


def digits(text):
    words,nums,*_=tokenize(text)
    return [words[i] for i in nums]


def _raw(row):
    # The scope builder has audited body and question together. No label
    # fields enter this projection, the model, or its plan decoder.
    body,question,text=(row[k] for k in ("body","question","text"))
    if not all(isinstance(v,str) and v.strip() for v in (body,question,text)):
        raise ValueError("invalid raw SVAMP text")
    observed=digits(text)
    neutral=None
    if not digits(question):
        neutral=body.rstrip()+" "+NEUTRAL_QUESTION
        if observed!=digits(neutral):
            raise ValueError("question-blind control changed physical decimal inventory")
    return text,observed,neutral


def _default_scorer(model,text,physical):
    with torch.inference_mode():
        features=collate([text])
        mask=features["num_mask"]
        if mask.shape[0]!=1 or int(mask.sum())!=physical:
            raise ValueError("visible decimal count not identical to public model mask")
        z=model(**features,dynamic=True)
    if not 3<=physical<=5:
        d=z.get("predicted_depth"); s=z.get("runtime_steps")
        out=dict(plan=None,status="refused",reason="outside_3_to_5_raw_scope")
        return dict(dynamic=out,fixed_two=out,predicted_depth=d,actual_steps=s)
    # The legal physical mask is already inside both decoders. No count value
    # can overwrite predicted depth. Fixed-two is an explicitly offline
    # counterfactual using the same acquired logits, not a second model call.
    return dict(dynamic=choose_dynamic(z,num_count=physical),
                fixed_two=choose_at_depth(z,2,num_count=physical),
                predicted_depth=z["predicted_depth"],actual_steps=z["runtime_steps"])


def _score(scope,pred,gold,answer,foils,observed,executor):
    plan=pred["plan"];status=pred["status"]
    if plan is None:
        return dict(rows=1,refused=1,plans=0,exact_plan=0,structural_plan=0,
                    exact_first=0,foil_selected=0,learned_answer=0,learned_attempted=0,
                    learned_completed=0,learned_refused=0)
    if status!="selected":
        raise ValueError("nonselected plan reached scoring")
    used=plan[::2];hits=set(used)&foils
    how=execute_learned(executor,observed,plan)
    return dict(rows=1,refused=0,plans=1,exact_plan=int(plan==gold),
                structural_plan=int(len(plan)==5 and canonical(plan)==canonical(gold)),
                exact_first=int(plan[:3]==gold[:3]),foil_selected=int(bool(hits)),
                learned_answer=int(how["status"]=="ok" and how["answer"]==answer),
                learned_attempted=1,learned_completed=int(how["status"]=="ok"),
                learned_refused=int(how["status"]!="ok"))


def evaluate_neural(rows,model,executor,*,scorer=None):
    """Run all original and eligible neutral raw forwards before opening keys."""
    if scorer is None:
        def scorer(text,n):
            return _default_scorer(model,text,n)
    public=[_raw(r) for r in rows]
    orig=[scorer(text,len(ds)) for text,ds,_ in public]
    neutral=[scorer(control,len(ds)) if control is not None else None
             for _,ds,control in public]

    original=defaultdict(Counter);blind=defaultdict(Counter)
    original_matched=defaultdict(Counter);delta=defaultdict(Counter)
    depth=defaultdict(Counter);known=defaultdict(Counter)
    for row,raw,p,q in zip(rows,public,orig,neutral,strict=True):
        _,ds,ntext=raw
        gold=list(row["plan"]);answer=row["answer"];foils=set(row["foil_pointers"]);n=len(ds)
        if (type(answer) is not int or row["depth"]!=2 or len(gold)!=5
                or set(gold[::2])&foils or set(gold[::2])|foils!=set(range(n))):
            raise ValueError("inconsistent offline exact SVAMP scope")
        group=["total",f"visible_{n}","with_foil" if foils else "no_foil"]
        answer0=execute_learned(executor,ds,gold)
        for g in group:
            known[g].update(rows=1,learned_completed=int(answer0["status"]=="ok"),
                            learned_answer=int(answer0["status"]=="ok" and answer0["answer"]==answer))
            depth[g].update(rows=1,predicted_2=int(p["predicted_depth"]==2),
                            predicted_3=int(p["predicted_depth"]==3),
                            actual_recurrent_steps=p["actual_steps"])
            if q is not None:
                depth["neutral_"+g].update(rows=1,predicted_2=int(q["predicted_depth"]==2),
                    predicted_3=int(q["predicted_depth"]==3),actual_recurrent_steps=q["actual_steps"])
        for mode in ("dynamic","fixed_two"):
            x=_score(mode,p[mode],gold,answer,foils,ds,executor)
            for g in group:original[f"{mode}:{g}"].update(x)
            if q is None:
                continue
            if ntext is None:
                raise AssertionError("noneligible matched control")
            y=_score(mode,q[mode],gold,answer,foils,ds,executor)
            lp,rp=p[mode]["plan"],q[mode]["plan"]
            both=lp is not None and rp is not None
            fp=lambda a: None if a is None else a[:3]
            for g in group:
                k=f"{mode}:{g}"
                original_matched[k].update(x);blind[k].update(y)
                delta[k].update(rows=1,both_plans=int(both),
                    changed_first=int(fp(lp)!=fp(rp)),changed_entire_plan=int(lp!=rp),
                    changed_first_both_plans=int(both and fp(lp)!=fp(rp)),
                    changed_entire_both_plans=int(both and lp!=rp),
                    changed_predicted_depth=int(p["predicted_depth"]!=q["predicted_depth"]),
                    original_only_exact=int(bool(x["exact_plan"] and not y["exact_plan"])),
                    neutral_only_exact=int(bool(y["exact_plan"] and not x["exact_plan"])),
                    both_exact=int(bool(x["exact_plan"] and y["exact_plan"])),
                    both_wrong=int(not x["exact_plan"] and not y["exact_plan"]))
    return dict(original=original,matched_original=original_matched,neutral=blind,
                paired_differences=delta,depth_and_work=depth,known_plan_neural_ceiling=known,
                raw_forward_allowed_fields=["body","question","text"],
                labels_consulted="after_all_original_and_neutral_forward_calls",
                fixed_two_offline_only=True,neutral_prompt=NEUTRAL_QUESTION,
                no_raw_or_per_example_payload=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=SVAMP_SOURCE)
    p.add_argument("--train",type=Path,default=GSM_SOURCE)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--executor",type=Path,required=True)
    p.add_argument("--executor-sha256")
    p.add_argument("--seed",type=int)
    p.add_argument("--threads",type=int,default=1,choices=(1,2,3,4))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--feasible",action="store_true")
    a=p.parse_args()
    from audit_svamp_two_step_scope_v50 import cohort
    from train_neural_cross_sentence_attention_v49 import load_model
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    start,cpu=perf_counter(),process_time()
    rows,scope=cohort(a.source,a.train)
    model,cfg=load_model(a.weights)
    if a.seed is not None and cfg.get("seed")!=a.seed:
        raise ValueError("checkpoint does not match requested seed")
    engine=load_executor(a.executor,expected_sha256=a.executor_sha256)
    if a.feasible:
        from audit_feasible_depth_v39 import legal_cap
        def scorer(text,n):
            h=model.depth.register_forward_hook(lambda _, args, logits:legal_cap(logits,n))
            try:
                value=_default_scorer(model,text,n)
            finally:
                h.remove()
            if n==3 and value["actual_steps"]!=2:
                raise ValueError("feasible path did not physically skip the extra step")
            return value
    else:
        scorer=None
    metrics=evaluate_neural(rows,model,engine,scorer=scorer)
    metrics["structural_feasible_depth_gate"]=a.feasible
    # Do not propagate arbitrary sidecar fields from the cohort to the report.
    metrics.update(v49_arm=cfg["arm"],seed=cfg["seed"],scope_rows=len(rows),
                   source_sha256=sha256(a.source.read_bytes()).hexdigest(),
                   gsm_train_sha256=sha256(a.train.read_bytes()).hexdigest(),
                   checkpoint_sha256=sha256(a.weights.read_bytes()).hexdigest(),
                   executor_sha256=sha256(a.executor.read_bytes()).hexdigest(),
                   wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    metrics["results"]={key:metrics.pop(key) for key in ("original","matched_original","neutral","paired_differences","depth_and_work","known_plan_neural_ceiling")}
    with NamedTemporaryFile(mode="w",dir=a.out.parent,delete=False) as f:
        json.dump(metrics,f,indent=2);f.write("\n");name=f.name
    os.replace(name,a.out)


if __name__=="__main__":
    main()
