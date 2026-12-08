"""Audit local versus global quantity adapters on unchanged exact and text panels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time
from types import SimpleNamespace

import numpy as np
import torch

from audit_aggregate_width import Deny,panel as aggregate_panel
from audit_asdiv_neural import verified_rows
from audit_constant_planner_external import evaluate,load_checkpoint
from audit_cross_op_pilot import changes,predict
from audit_fact_order_alignment import run as fact_alignment
from audit_neural_plan_execution import arithmetic
from audit_question_sensitivity import source
from audit_rationale_blind import data_for
from audit_relation_pairs import both,load as load_relations
from learned_division_selector import Ranker
from learned_gsm_baseline import read
from train_constant_planner import prepare


def run(a):
    torch.set_num_threads(a.threads)
    wall,cpu=perf_counter(),process_time()
    core=arithmetic(a.arithmetic)
    division=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("mismatched arithmetic pair")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    va,vf=verified_rows(a.asdiv,a.gsm)
    agg,af,apin=aggregate_panel(a.aggregate,a.gsm,a.svamp,a.asdiv)
    relation=load_relations(a.relations,Deny(()))
    panels=dict(gsm=read(a.gsm,"test"),asdiv=va,aggregate=agg,relations=relation,
                svamp=[dict(question=r["Body"]+" "+r["Question"],answer=f'#### {r["Answer"]}') for r in source(a.svamp)])
    order=r=None
    if a.fact_panel is not None:
        order=fact_alignment(SimpleNamespace(panel=a.fact_panel,threads=a.threads,weights=[a.global_,a.local]))
        r=json.loads(a.fact_panel.read_text())
        gsm=panels["gsm"]
        panels["fact_order"]=[dict(question=item[k],answer=gsm[item["id"]]["answer"])
                              for item in r for k in ("original","permuted")]
    v,_,d,ids=prepare(a.gsm,include_source_ids=True)
    held=d["enhanced"]["held"]
    caches={k:{} for k in panels}
    state=None
    arms={}
    matches={}
    for f,route in zip((a.global_,a.local),("global","local"),strict=True):
        obj=load_checkpoint(f)
        net,v2,c=obj
        if v2!=v or c.get("quantity_context_route")!=route or c.get("quantity_context_steps")!=600:
            raise ValueError("unexpected routed checkpoint")
        clean={k:z for k,z in c.items() if k!="quantity_context_route"}
        if state is not None and state!=clean: raise ValueError("unmatched arms")
        state=clean
        first,whole,stages=predict(net,held)
        matches[route]=(first,whole)
        o=dict(held=dict(rows=len(held),exact_first=len(first),exact_whole=len(whole),stages=stages),
               weights_sha256=sha256(f.read_bytes()).hexdigest(),scores={},
               residual_gain=float(net.span_gain.detach()))
        for k,rows in panels.items():
            ev=evaluate(f,rows,core,division,offline=False,with_indices=True,arith_cache=caches[k],batch_size=64,loaded=obj)
            nums=set(ev["verified_indices"]["neural"])
            o["scores"][k]=dict(rows=len(rows),counts=ev["counters"]["neural"],verified_indices=sorted(nums))
            if k in ("fact_order","relations"):
                o["scores"][k]["both_correct_pairs"]=both(nums,len(rows))
            if k=="relations":
                po,wo,z=predict(net,data_for(v,relation))
                o["scores"][k].update(exact_first=len(po),exact_both_first=both(po,len(rows)),
                                      exact_program=len(wo),exact_both_program=both(wo,len(rows)))
        arms[route]=o
    new,old=arms["local"],arms["global"]
    gain={k:new["scores"][k]["counts"].get("correct",0)-old["scores"][k]["counts"].get("correct",0) for k in panels}
    first,whole=[changes(matches["global"][j],matches["local"][j]) for j in (0,1)]
    gate=first["linked"]-first["control"]>=15 and whole["linked"]>=whole["control"] and (
        gain["gsm"]>=5 and gain["svamp"]>=-3 and gain["asdiv"]>=-5)
    return dict(seed=state["seed"],arms=arms,first_action=first,whole_program=whole,gains=gain,passes_seed_gate=gate,
                fact_alignment=order,aggregate_sha256=apin,aggregate_scope=af,asdiv_filters=vf,
                held_source_ids_sha256=sha256(json.dumps(ids["enhanced"]["held"],separators=(",",":")).encode()).hexdigest(),
                wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","svamp","asdiv","aggregate","local"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--global",type=Path,required=True,dest="global_")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--fact-panel",type=Path)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("--relations",type=Path,default=Path("data/neurally_sealed_relations.json"))
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
