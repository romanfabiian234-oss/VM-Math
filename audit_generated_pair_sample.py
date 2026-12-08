"""Check a fixed family-balanced sample of newly generated question pairs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import numpy as np
import torch

from audit_constant_planner_external import evaluate
from audit_neural_plan_execution import arithmetic
from learned_division_selector import Ranker


def run(a):
    torch.set_num_threads(2)
    raw=a.held.read_bytes()
    sha=sha256(raw).hexdigest()
    if sha!="493d7bf19b53bcab0c731ce7b9ba16bfb69becdc65c4971dc7491991ec1aad47":
        raise ValueError("wrong held data snapshot")
    rows={}
    for line in raw.splitlines():
        r=json.loads(line)
        rows.setdefault(r["family"],[]).append(r["queries"])
    rng=Random(601985)
    clipped={k:[q for pair in rng.sample(rows[k],100) for q in pair] for k in sorted(rows)}
    ranked=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        m=json.loads(str(z["metadata"]))
        if m["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("mismatched arithmetic")
        ranked.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    core=arithmetic(a.arithmetic)
    scores={}
    for w in a.weights:
        s={}
        cache={}
        for k,r in clipped.items():
            output=evaluate(w,r,core,ranked,pairs=True,offline=False,batch_size=80,arith_cache=cache)
            s[k]=output["counters"]["neural"]
        scores[w.name]=s
    return dict(held_sha256=sha,sample_seed=601985,pairs_per_family=100,
                sampling_note="predeclared held-only sample; no questions used in training",
                results=scores)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("held",type=Path)
    p.add_argument("weights",type=Path,nargs="+")
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2))
