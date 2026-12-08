"""Verify the matched two-arm, two-seed comparison and measure response time."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from audit_neural_plan_execution import arithmetic
from factored_neural_ledger import FactoredLedger
from learned_division_selector import Ranker
from learned_neural_ledger import batch, infer_amounts, score
from neural_ledger_panel import ledger_pairs, seal


def load(weights):
    with np.load(weights, allow_pickle=False) as z:
        cfg = json.loads(str(z["metadata"]))
        vocab = z["vocab"].tolist()
        net = FactoredLedger(vocab, cfg["factor_study"] == "factor")
        net.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in z.files
                             if k not in ("metadata","vocab")})
    return net.eval(), vocab, cfg


@torch.no_grad()
def latency(net, vocab, core, division, rows):
    def one(row):
        x = batch([row], vocab, canonical_names=True)
        inferred = (net(*x[:-1]).argmax(-1)-1).tolist()
        return infer_amounts(core, division, [row], inferred)
    for row in rows[:10]:
        one(row)
    durations = []
    for row in rows:
        start = perf_counter()
        one(row)
        durations.append((perf_counter()-start)*1000)
    return dict(samples=len(durations), median_ms_single=median(durations),
                p90_ms_single=float(np.quantile(durations,.9)))


def run(args):
    torch.set_num_threads(1)
    core = arithmetic(args.arithmetic)
    division = Ranker()
    with np.load(args.division, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        if meta["base_sha256"] != sha256(args.arithmetic.read_bytes()).hexdigest():
            raise ValueError("mismatched neural arithmetic")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    panels = {}
    for name, seed, span in (("short",66213,(3,4,5,6)),("long",66214,(9,10,11,12))):
        panels[name] = ledger_pairs(seed,320,span,names=True,phrases=True,structural=True,
                                    matched_atoms=True,recomposed=True)
    arms, bits, metrics = {}, {}, []
    for path in args.weights:
        net, vocab, cfg = load(path)
        key = (cfg["seed"],cfg["factor_study"])
        if key in arms:
            raise ValueError("duplicated trial")
        arms[key] = cfg
        bits[key] = {k: [] for k in panels}
        out = {}
        for k,p in panels.items():
            v = score(net,p,vocab,core,division,canonical_names=True,diagnose=True,
                      pair_outcomes=bits[key][k])
            timed_rows = [row for pair in p[:64] for row in pair]
            out[k] = dict(panel_sha256=seal(p),**v,**latency(net,vocab,core,division,timed_rows))
        metrics.append(dict(config=cfg, weights_sha256=sha256(path.read_bytes()).hexdigest(), panels=out))
    matched = {}
    for seed in (37,83):
        a, b = (seed,"shortcut"), (seed,"factor")
        trim = lambda x:{k:v for k,v in x.items() if k!="factor_study"}
        if trim(arms[a]) != trim(arms[b]):
            raise ValueError("unmatched training contracts")
        d = {}
        for k in panels:
            cases = list(zip(bits[a][k],bits[b][k],strict=True))
            d[k] = dict(new_wins=sum(not x and y for x,y in cases),
                        regressions=sum(x and not y for x,y in cases),
                        both_correct=sum(x and y for x,y in cases))
        matched[str(seed)] = d
    return dict(runs=metrics,matched_pairs=matched,torch_threads=1)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",type=Path,nargs=4)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2))
