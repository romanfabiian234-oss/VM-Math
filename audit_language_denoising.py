"""Compare paired warmup arms on free original planner outputs and neural answers."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch

from audit_aggregate_width import Deny,panel as aggregate_panel
from audit_asdiv_neural import verified_rows
from audit_constant_planner_external import evaluate,load_checkpoint
from audit_cross_op_pilot import changes,predict
from audit_neural_plan_execution import arithmetic
from audit_question_sensitivity import source
from audit_rationale_blind import data_for
from audit_relation_pairs import both,load as load_relations
from learned_division_selector import Ranker
from learned_gsm_baseline import Q,UNK,read
from train_constant_planner import prepare
from train_language_denoising import CORPUS,question


def run(a):
    torch.set_num_threads(a.threads)
    wall,cpu=perf_counter(),process_time()
    core=arithmetic(a.arithmetic)
    div=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("arithmetic checkpoint mismatch")
        div.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    arows,filters=verified_rows(a.asdiv,a.gsm)
    sv=[dict(question=r["Body"]+" "+r["Question"],answer=f'#### {r["Answer"]}') for r in source(a.svamp)]
    agg,acount,apin=aggregate_panel(a.aggregate,a.gsm,a.svamp,a.asdiv)
    sealed=load_relations(a.relations,Deny(()))
    used={k:{} for k in ("gsm","svamp","asdiv","aggregate","relations")}
    rows=dict(gsm=read(a.gsm,"test"),svamp=sv,asdiv=arows,aggregate=agg,
              relations=[dict(question=x["question"],answer=x["answer"]) for x in sealed])
    _,_,data,ids=prepare(a.gsm,include_source_ids=True)
    src=read(a.gsm,"train")
    held=data["enhanced"]["held"]
    scopes={}
    meta=None
    vocab=None
    exact={}
    for f,arm in zip((a.scrambled,a.ordered),("scrambled","ordered"),strict=True):
        obj=load_checkpoint(f)
        net,v,cfg=obj
        if (cfg["language_denoising"]!=arm or cfg.get("pinned_language_corpus")!=CORPUS or
            (cfg.get("warm_steps"),cfg.get("fit_steps"))!=(300,500)):
            raise ValueError("checkpoint does not match the preregistered corpus, role and budget")
        x={k:v for k,v in cfg.items() if k!="language_denoising"}
        if meta is not None and (x!=meta or vocab!=v): raise ValueError("arms differ outside the route")
        meta,vocab=x,v
        dic={s:i for i,s in enumerate(v)}
        adapted=[]
        for i,(_,expected_pos,y) in zip(ids["enhanced"]["held"],held,strict=True):
            z,p=question(src[i]["question"])
            if p!=expected_pos or z[0]!="<question>": raise ValueError("held numbering changed")
            adapted.append(([dic.get(w,UNK) for w in z],p,y))
        first,whole,stages=predict(net,adapted)
        exact[arm]=(first,whole)
        d=dict(weights_sha256=sha256(f.read_bytes()).hexdigest(),
               held=dict(first_exact=len(first),exact=len(whole),rows=len(held),stages=stages),bench={})
        for name,cases in rows.items():
            ev=evaluate(f,cases,core,div,offline=False,with_indices=True,arith_cache=used[name],
                        batch_size=64,loaded=obj)
            good=set(ev["verified_indices"]["neural"])
            d["bench"][name]=dict(rows=len(cases),counts=ev["counters"]["neural"],verified_indices=sorted(good))
            if name=="relations":
                g,h,s=predict(net,data_for(v,sealed))
                d["bench"][name].update(full_answer_pairs=both(good,len(cases)),exact_first_action_pairs=both(g,len(cases)),
                                        exact_full_program_pairs=both(h,len(cases)),exact_full_programs=len(h),stages=s)
        scopes[arm]=d
    control,test=(scopes[x] for x in ("scrambled","ordered"))
    cb,tb=control["bench"],test["bench"]
    def delta(k):
        return tb[k]["counts"].get("correct",0)-cb[k]["counts"].get("correct",0)
    delta_held=test["held"]["exact"]-control["held"]["exact"]
    gate=(delta("gsm")>=5 and delta_held>=0 and delta("svamp")>=-3 and
          (delta_held>=8 or tb["relations"]["full_answer_pairs"]>cb["relations"]["full_answer_pairs"]))
    return dict(seed=meta["seed"],results=scopes,gate=gate,exact_held_paired=changes(exact["scrambled"][1],exact["ordered"][1]),
                exact_held_first_paired=changes(exact["scrambled"][0],exact["ordered"][0]),asdiv_filters=filters,
                aggregate_scope=acount,aggregate_sha256=apin,wall_seconds=perf_counter()-wall,
                cpu_seconds=process_time()-cpu,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","svamp","asdiv","aggregate","scrambled","ordered"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("--relations",type=Path,default=Path("data/neurally_sealed_relations.json"))
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
