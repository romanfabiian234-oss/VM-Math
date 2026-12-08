"""Evaluate no-warmup at equal supervised exposure; compare to already scored arms."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from audit_aggregate_width import Deny,panel as aggregate_panel
from audit_asdiv_neural import verified_rows
from audit_constant_planner_external import evaluate,load_checkpoint
from audit_cross_op_pilot import predict
from audit_neural_plan_execution import arithmetic
from audit_question_sensitivity import source
from audit_relation_pairs import both,load as load_relations
from learned_division_selector import Ranker
from learned_gsm_baseline import UNK,read
from train_constant_planner import prepare
from train_language_denoising import CORPUS,question


def run(a):
    torch.set_num_threads(a.threads)
    start,cpu=perf_counter(),process_time()
    net,v,config=load_checkpoint(a.weights)
    if config["language_denoising"]!="no-warmup" or config["fit_steps"]!=500 or config["warm_steps"]!=0:
        raise ValueError("wrong direct supervised-only control")
    previous=json.loads(a.comparison.read_text())
    if previous["seed"]!=config["seed"] or config["pinned_language_corpus"]!=CORPUS:
        raise ValueError("different language pilot")
    core=arithmetic(a.arithmetic)
    div=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("bad arithmetic linkage")
        div.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    arows,_=verified_rows(a.asdiv,a.gsm)
    agg,_,_=aggregate_panel(a.aggregate,a.gsm,a.svamp,a.asdiv)
    rel=load_relations(a.relations,Deny(()))
    corpus=dict(gsm=read(a.gsm,"test"),svamp=[dict(question=r["Body"]+" "+r["Question"],answer=f'#### {r["Answer"]}') for r in source(a.svamp)],
                asdiv=arows,aggregate=agg,relations=[dict(question=x["question"],answer=x["answer"]) for x in rel])
    scores={}
    obj=(net,v,config)
    for k,rows in corpus.items():
        e=evaluate(a.weights,rows,core,div,offline=False,with_indices=True,batch_size=64,loaded=obj)
        pred=set(e["verified_indices"]["neural"])
        ref={m:set(previous["results"][m]["bench"][k]["verified_indices"]) for m in ("ordered","scrambled")}
        scores[k]=dict(counts=e["counters"]["neural"],verified_indices=sorted(pred),rows=len(rows),
                       paired={m:dict(control_only=len(pred-setr),warmup_only=len(setr-pred),both=len(pred&setr))
                               for m,setr in ref.items()})
        if k=="relations": scores[k]["correct_pairs"]=both(pred,len(rows))
    words={w:i for i,w in enumerate(v)}
    raw=read(a.gsm,"train")
    _,_,data,ids=prepare(a.gsm,include_source_ids=True)
    stable=[]
    for i,(_,old,y) in zip(ids["enhanced"]["held"],data["enhanced"]["held"],strict=True):
        x,p=question(raw[i]["question"])
        if p!=old: raise ValueError("control pointer indexing differs")
        stable.append(([words.get(w,UNK) for w in x],p,y))
    f,h,k=predict(net,stable)
    return dict(seed=config["seed"],weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),config=config,
                held=dict(exact=len(h),first=len(f),rows=len(stable),by_departure=k),scores=scores,
                wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","svamp","asdiv","aggregate","weights","comparison"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("--relations",type=Path,default=Path("data/neurally_sealed_relations.json"))
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
