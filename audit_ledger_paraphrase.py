"""Match paraphrase runs on directional question pairs with fixed held stories."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from audit_factored_ledger import load
from audit_neural_plan_execution import arithmetic
from learned_division_selector import Ranker
from learned_neural_ledger import batch, score
from ledger_paraphrase import direction_pairs
from neural_ledger_panel import seal


def run(a):
    torch.set_num_threads(1)
    core = arithmetic(a.arithmetic)
    division = Ranker()
    with np.load(a.division, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        if meta["base_sha256"] != sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("mismatched neural arithmetic")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    panels = {"short": direction_pairs(77821,320,(3,4,5,6)),
              "long": direction_pairs(77822,320,(9,10,11,12))}
    results, outcomes, configs = [], {}, {}
    for path in a.weights:
        model, voc, cfg = load(path)
        assert cfg["factor_study"]=="factor" and cfg["role_study"]=="aux"
        mode = cfg.get("paraphrase_study","base")
        key = (cfg["seed"],mode)
        if key in configs:
            raise ValueError("duplicate seed/condition")
        configs[key] = cfg
        vals = {}
        outcomes[key] = {}
        for name,pairs in panels.items():
            rows = [r for p in pairs for r in p]
            if batch(rows,voc,canonical_names=True)[0].eq(1).any():
                raise ValueError("out-of-vocabulary directional holdout")
            bits = []
            vals[name] = dict(panel_sha256=seal(pairs),**score(
                model,pairs,voc,core,division,canonical_names=True,diagnose=True,pair_outcomes=bits))
            outcomes[key][name] = bits
        results.append(dict(config=cfg,weights_sha256=sha256(path.read_bytes()).hexdigest(),metrics=vals))
    comparisons = {}
    for seed in (37,83):
        for mode in ("question","both"):
            k1,k2 = (seed,"base"),(seed,mode)
            omit = ("training_panel","paraphrase_study")
            equip = lambda k:{u:v for u,v in configs[k].items() if u not in omit}
            if equip(k1)!=equip(k2):
                raise ValueError("unmatched experiment")
            for panel in panels:
                a,b = outcomes[k1][panel],outcomes[k2][panel]
                d = list(zip(a,b,strict=True))
                comparisons[f"{seed}_{mode}_{panel}"] = dict(
                    wins=sum(not x and y for x,y in d),lost=sum(x and not y for x,y in d))
    return dict(runs=results,matched_pair_changes=comparisons)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",type=Path,nargs=6)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2))
