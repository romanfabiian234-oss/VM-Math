"""Free neural answer on a tiny derivation-paired TRAIN development sample."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from audit_constant_planner_external import evaluate,load_checkpoint
from audit_neural_plan_execution import arithmetic
from audit_relation_pairs import both
from learned_division_selector import Ranker


PIN="source-goal-derived-checks-only"


def run(a):
    torch.set_num_threads(a.threads)
    raw=a.panel.read_bytes()
    x=json.loads(raw)
    if len(x)!=a.expected_pairs or not 5<=len(x)<=24 or len({r["source_id"] for r in x})!=len(x):
        raise ValueError("not the declared sibling feasibility slice")
    if a.panel_sha256 and sha256(raw).hexdigest()!=a.panel_sha256:
        raise ValueError("does not match the sealed panel")
    rr=[dict(question=f'{r["body"]} {q}',answer=f"#### {v}") for r in x
        for q,v in zip(r["queries"],r["answers"],strict=True)]
    core=arithmetic(a.arithmetic)
    d=Ranker()
    with np.load(a.division,allow_pickle=False) as s:
        if json.loads(str(s["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong arithmetic checkpoints")
        d.load_state_dict({"score.weight":torch.from_numpy(s["score.weight"].copy())})
    out=[]
    for w in a.weights:
        loaded=load_checkpoint(w)
        r=evaluate(w,rr,core,d,offline=False,loaded=loaded,with_indices=True,batch_size=32)
        scores=set(r["verified_indices"]["neural"])
        out.append(dict(seed=loaded[2]["seed"],mode=loaded[2].get("paired_replay","base"),
                        weights_sha256=sha256(w.read_bytes()).hexdigest(),
                        counts=r["counters"]["neural"],pairs=both(scores,len(rr)),
                        correct_question_ids=[f'{x[j//2]["source_id"]}-{j%2}' for j in sorted(scores)]))
    return dict(source=PIN,rows=len(rr),pairs=len(x),panel_sha256=sha256(raw).hexdigest(),results=out,
                caveat="derived from stories in original GSM8K TRAIN; no generalization claim, no fitting")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--expected-pairs",type=int,default=6)
    p.add_argument("--panel-sha256")
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("weights",type=Path,nargs=4)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
