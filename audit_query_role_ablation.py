"""Hold weights fixed while switching off the learned late operation channel."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from audit_neural_plan_execution import arithmetic
from binding_panel import panel,panel_hash
from learned_division_selector import Ranker
from learned_query_binding import ContextualBinding,test


def run(a):
    torch.set_num_threads(1)
    net=ContextualBinding(True)
    with np.load(a.weights,allow_pickle=False) as z:
        meta=json.loads(str(z["metadata"]))
        if meta.get("operation_from_operands")!="enabled":
            raise ValueError("weights did not train a late operation head")
        net.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in z.files if k not in ("metadata","vocab")})
    net.eval()
    core=arithmetic(a.arithmetic)
    d=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("mismatched arithmetic components")
        d.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    variants={"known_style":panel(612079,480),
              "new_names":panel(612079,480,fresh_names=True),
              "new_phrases":panel(612079,480,fresh_phrases=True),
              "both":panel(612079,480,fresh_names=True,fresh_phrases=True)}
    output={}
    for state in (True,False):
        net.linked=state
        output[str(state)]={k:dict(panel_sha256=panel_hash(v),**test(net,v,core,d)) for k,v in variants.items()}
    return dict(weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),outputs=output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",type=Path)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2))
