"""Separate name shift from phrasing shift without changing trained weights."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from audit_neural_plan_execution import arithmetic
from learned_division_selector import Ranker
from learned_neural_ledger import SignLedger,score
from neural_ledger_panel import ledger_pairs,seal


def run(a):
    torch.set_num_threads(1)
    core=arithmetic(a.arithmetic)
    d=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        cfg=json.loads(str(z["metadata"]))
        if cfg["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("unmatched arithmetic models")
        d.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    panels={name:ledger_pairs(92641,320,(3,4,5,6),**flags)
             for name,flags in (("new_names",dict(names=True)),
                                 ("new_phrases",dict(phrases=True)))}
    results=[]
    for w in a.weights:
        with np.load(w,allow_pickle=False) as z:
            c=json.loads(str(z["metadata"]))
            v=z["vocab"].tolist()
            model=SignLedger(len(v),c["mode"]=="contextual")
            model.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in z.files if k not in ("vocab","metadata")})
        model.eval()
        results.append(dict(mode=c["mode"],weights_sha256=sha256(w.read_bytes()).hexdigest(),
                            metrics={key:dict(panel_sha256=seal(value),**score(model,value,v,core,d))
                                     for key,value in panels.items()}))
    return {"results":results}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",type=Path,nargs="+")
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2))
