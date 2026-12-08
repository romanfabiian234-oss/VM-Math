"""Frozen neural end-to-end comparisons for the relevance study."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from audit_asdiv_neural import verified_rows
from audit_constant_planner_external import evaluate, goal_pairs
from audit_neural_plan_execution import arithmetic
from audit_question_sensitivity import source
from learned_division_selector import Ranker
from learned_gsm_baseline import read
from neural_paired_metrics import paired_changes


def run(a):
    torch.set_num_threads(1)
    neural = arithmetic(a.arithmetic)
    ranker = Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        meta=json.loads(str(z["metadata"]))
        if meta["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("arithmetic pin mismatch")
        ranker.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    svamp=[dict(question=r["Body"]+" "+r["Question"],answer=f'#### {r["Answer"]}')
           for r in source(a.svamp)]
    asdiv,filters=verified_rows(a.asdiv,a.gsm)
    panels={"gsm":read(a.gsm,"test"),"svamp":svamp,"asdiv":asdiv,"pair":goal_pairs()}
    started=perf_counter()
    comparisons, trials = {}, {}
    for name,rows in panels.items():
        solutions={}
        cache={}
        for path in a.weights:
            item=evaluate(path,rows,neural,ranker,pairs=name=="pair",with_indices=True,
                          offline=False,batch_size=80,arith_cache=cache)
            cfg=item["config"]
            key=f'{cfg["seed"]}_{cfg.get("support_route","base")}'
            if key in solutions:
                raise ValueError("duplicate audit branch")
            solutions[key]=set(item.pop("verified_indices")["neural"])
            trials.setdefault(key,{})[name]=item
        comparisons[name]={}
        for seed in (37,83):
            for control in ("detached","base"):
                k1,k2=f"{seed}_{control}",f"{seed}_linked"
                comparisons[name][f"{control}_vs_linked_{seed}"]=paired_changes(solutions[k1],solutions[k2])
    return dict(results=trials,matched_end_to_end=comparisons,asdiv_filters=filters,
                audit_wall_seconds=perf_counter()-started)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("--svamp",type=Path,required=True)
    p.add_argument("--asdiv",type=Path,required=True)
    p.add_argument("weights",type=Path,nargs=6)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2))
