"""Offline transfer-story fault isolation; do not use these arms in inference."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import torch
from audit_neural_transfer_story import physical, exact_offline
from neural_transfer_story import collate,execute_plan
from train_neural_transfer_story import load_model as load_router
from train_neural_hidden_rule_ordinal_atoms import load_model as load_executor

REPLACEMENTS={
 "head": (),
 "known_answerable": (),
 "known_opening": (0,),
 "known_events": (2,4),
 "known_op_signs": (1,3),
 "known_pointers": (0,2,4),
 "known_plan": (0,1,2,3,4),
}


def run(a):
    c,w=process_time(),perf_counter()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    model,cfg=load_router(a.weights)
    arith,calc=load_executor(a.executor)
    if cfg["seed"]!=a.seed or calc["seed"]!=a.seed:raise ValueError("seed mismatch")
    b=a.fixture.read_bytes()
    if sha256(b).hexdigest()!=a.fixture_sha:raise ValueError("different sealed fixture")
    panel=json.loads(b)["rows"]
    if len(panel)!=a.expected_rows:raise ValueError("fixture count differs")
    results={k:Counter() for k in REPLACEMENTS}
    root=Counter()
    details=[]
    for r in panel:
        text,nums=physical(r)
        with torch.inference_mode():
            o=model(**collate([text]))
        p=[int(o[k][0].argmax())-(k in ("op1","op2")) for k in ("initial","op1","event1","op2","event2")]
        accepts=bool(int(o["answerable"][0].argmax()))
        gold=r["plan"]
        detail=dict(id=r["id"],status=r["status"],unconstrained_head=p,accepted_head=accepts)
        if gold is None:
            root["unknown_rows"]+=1
            root["unknown_head_accepts"]+=accepts
            details.append(detail);continue
        y,_=exact_offline(nums,gold)
        if y!=r["answer"]:raise ValueError("arithmetic label mismatch")
        root.update(rows=1, head_accepts=accepts, opening_exact=p[0]==gold[0],
                    event_locations_exact=p[2:5:2]==gold[2:5:2],signs_exact=p[1:4:2]==gold[1:4:2],
                    events_both_unordered=sorted(p[2:5:2])==sorted(gold[2:5:2]),
                    exact_all=p==gold, invalid_collision=len({p[0],p[2],p[4]})!=3)
        flags={}
        for arm, indices in REPLACEMENTS.items():
            active=(accepts or arm!="head")
            pred=[gold[j] if j in indices else p[j] for j in range(5)]
            z=execute_plan(arith,text,pred) if active else {"status":"head_refused","answer":None}
            hit=z["answer"]==y
            flags[arm]=dict(plan=pred if active else None,numeric_hit=hit,status=z["status"])
            results[arm].update(rows=1,exact=pred==gold and active,number_correct=hit,
                                refused=z["status"]!="ok",wrong=bool(z["status"]=="ok" and not hit))
        details.append({**detail,"offline_from_gold":flags})
    data=dict(results=results,components=root,details=details,cpu_seconds=process_time()-c,
              wall_seconds=perf_counter()-w,config=cfg,fixture_sha256=a.fixture_sha,
              scope="offline component upper bounds use verified plan parts; no evaluated model contains them")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    t=a.out.with_suffix(".tmp");t.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n");t.replace(a.out)
    print(json.dumps(dict(results=results,components=root)))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--executor",type=Path,required=True)
    p.add_argument("--fixture",type=Path,required=True)
    p.add_argument("--fixture-sha",required=True)
    p.add_argument("--expected-rows",type=int,required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    run(p.parse_args())
