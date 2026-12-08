"""Evaluate paired reachable-pointer fits without reference assistance."""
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
from audit_quantity_role import load as role_panel
from audit_question_sensitivity import source
from audit_rationale_blind import data_for
from audit_relation_pairs import both,load as operation_panel
from learned_division_selector import Ranker
from learned_gsm_baseline import read
from train_constant_planner import prepare


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    wall,cpu=perf_counter(),process_time()
    core=arithmetic(a.arithmetic);div=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("arithmetic checkpoint link changed")
        div.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    role,_=role_panel(Path("data/role-grounding-pairs.json"),Deny(()))
    op=operation_panel(Path("data/neurally_sealed_relations.json"),Deny(()))
    asdiv,asf=verified_rows(a.asdiv,a.gsm)
    agg,agf,ag=aggregate_panel(a.aggregate,a.gsm,a.svamp,a.asdiv)
    s=source(a.svamp)
    panels=dict(gsm=read(a.gsm,"test"),asdiv=asdiv,aggregate=agg,role=role,operation=op,
                svamp=[dict(question=z["Body"]+" "+z["Question"],answer=f'#### {z["Answer"]}') for z in s])
    cases={k:{} for k in panels}
    v,_,d,ids=prepare(a.gsm,include_source_ids=True)
    held=d["enhanced"]["held"]
    first={};complete={};out={};old=None
    for p,arm in zip((a.ordinary,a.attenuated),("ordinary","attenuated"),strict=True):
        net,words,c=load_checkpoint(p)
        z={k:x for k,x in c.items() if k not in ("reachable_pointer_training","reachable_pointer_attenuation")}
        fit_sha=sha256(json.dumps(ids["enhanced"]["train"],separators=(",",":")).encode()).hexdigest()
        if (words!=v or c.get("reachable_pointer_training")!=arm or c.get("reachable_pointer_steps")!=450
                or c.get("reachable_pointer_attenuation")!=(1. if arm=="ordinary" else .15)
                or c.get("fit_pointer_source_sha256")!=fit_sha or c.get("seed")!=c.get("reachable_pointer_seed")
                or c.get("initial_sha256")!=sha256(a.base.read_bytes()).hexdigest()):
            raise ValueError("unmatched program, arm, baseline or data")
        if old is not None and old!=z: raise ValueError("paired contract misaligned")
        old=z
        f,w,stages=predict(net,held)
        first[arm]=f;complete[arm]=w
        reco=dict(weights_sha256=sha256(p.read_bytes()).hexdigest(),
                  held=dict(first=len(f),whole=len(w),rows=len(held),by_departure=stages),scores={})
        for k,rows in panels.items():
            e=evaluate(p,rows,core,div,offline=False,loaded=(net,v,c),batch_size=64,
                       with_indices=True,arith_cache=cases[k])
            y=set(e["verified_indices"]["neural"])
            reco["scores"][k]=dict(rows=len(rows),counts=e["counters"]["neural"],verified_indices=sorted(y))
            if k in ("role","operation"):
                m,t,r=predict(net,data_for(v,rows))
                reco["scores"][k].update(first=len(m),first_pair=both(m,len(rows)),full=len(t),full_pair=both(t,len(rows)),
                                         answer_pairs=both(y,len(rows)),by_departure=r)
        out[arm]=reco
    a0,b0=(out[k]["scores"] for k in ("ordinary","attenuated"))
    gains={k:b0[k]["counts"].get("correct",0)-a0[k]["counts"].get("correct",0) for k in panels}
    paired_whole=changes(complete["ordinary"],complete["attenuated"])
    passgate=(gains["gsm"]>=5 and len(complete["attenuated"])>=len(complete["ordinary"])
              and gains["svamp"]>=-3 and gains["asdiv"]>=-5)
    return dict(seed=old["seed"],arms=out,gains=gains,pass_seed_gate=passgate,fit_ids_sha256=fit_sha,
                held_ids_sha256=sha256(json.dumps(ids["enhanced"]["held"],separators=(",",":")).encode()).hexdigest(),
                paired_held_first=changes(first["ordinary"],first["attenuated"]),
                paired_held_whole=paired_whole,
                aggregate_sha256=ag,aggregate_scope=agf,asdiv_scope=asf,wall_seconds=perf_counter()-wall,
                cpu_seconds=process_time()-cpu,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","svamp","asdiv","aggregate","ordinary","attenuated","base"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
