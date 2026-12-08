"""Offline exact arithmetic audit of learned atom outputs on unseen coordinates."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import resource
from time import perf_counter, process_time

import torch

from audit_hidden_rule_induction_reference import grammar, evaluate_rule

ORDINAL_DOMAIN = tuple(range(-7, 8))


def offline_atoms():
    guards = dict.fromkeys(r[:-2] for _, r in grammar())
    assert len(guards) == 54
    return tuple(guards)


def targets(g, x):
    i, j, k, op, rhs, rel = g
    a, b, c = x[i], x[j], x[k]
    # Independent offline integer comparisons, not available to either NN.
    d = a + b if op == "+" else a - b
    t = c if rhs == "third" else 0
    active = d < t if rel == "lt" else d <= t if rel == "le" else d == t
    # evaluate_rule selects the same arm in both branches for this offline probe.
    return active, [evaluate_rule((*g, u, u), x) for u in range(8)]


@torch.inference_mode()
def audit(model, radius):
    points = [x for x in product(range(-radius, radius + 1), repeat=3) if max(map(abs, x)) == radius]
    exact_guard = exact_value = value_domain = all_known_values = all_exact = 0
    total_g = len(points) * 54
    total_v = total_g * 8
    anomalies = dict(lt=[0,0],le=[0,0],eq=[0,0])
    guards = offline_atoms()
    for off in range(0, len(points), 24):
        batch = points[off:off+24]
        expected = [[targets(g, x) for g in guards] for x in batch]
        gold_g = torch.tensor([[z[0] for z in r] for r in expected], dtype=torch.bool)
        gold_y = torch.tensor([[z[1] for z in r] for r in expected], dtype=torch.long)
        g, y = model(torch.tensor(batch, dtype=torch.long))
        if (g.shape != gold_g.shape or y.shape != (*gold_y.shape, len(ORDINAL_DOMAIN))
                or not torch.isfinite(g).all() or not torch.isfinite(y).all()):
            raise ValueError("unexpected neural logits")
        good_g = (g > 0) == gold_g
        good_y = (y.argmax(-1) + ORDINAL_DOMAIN[0]) == gold_y
        supported = (gold_y >= ORDINAL_DOMAIN[0]) & (gold_y <= ORDINAL_DOMAIN[-1])
        for rel, values in anomalies.items():
            idx = [i for i, p in enumerate(guards) if p[-1] == rel]
            values[0] += int(good_g[:, idx].sum())
            values[1] += len(batch) * len(idx)
        exact_guard += int(good_g.sum())
        exact_value += int(good_y.sum())
        value_domain += int(supported.sum())
        all_known_values += int(supported.flatten(1).all(1).sum())
        all_exact += int((good_g.all(1) & good_y.flatten(1).all(1)).sum())
    h = sha256(json.dumps(points, separators=(",", ":")).encode()).hexdigest()
    return dict(radius=radius, points=len(points), points_sha256=h, guards_exact=exact_guard,
                guards_total=total_g, guards_by_relation=anomalies, values_exact=exact_value,
                values_total=total_v, values_representable=value_domain,
                values_unrepresentable=total_v-value_domain, all_values_representable_points=all_known_values,
                completely_exact_points=all_exact)


def run(a):
    start, wall = process_time(), perf_counter()
    if a.decoder == "original":
        from train_neural_hidden_rule_atoms import load_model
    else:
        from train_neural_hidden_rule_ordinal_atoms import load_model
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    net, cfg = load_model(a.weights)
    if cfg["seed"] != a.seed:
        raise ValueError("different trained seed")
    rows = [audit(net, rad) for rad in (3,4)]
    z = dict(config=cfg, results=rows, decoder=a.decoder, seed=a.seed, label_domain=ORDINAL_DOMAIN,
             weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
             cpu_seconds=process_time()-start, wall_seconds=perf_counter()-wall,
             peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+"\n")
    tmp.replace(a.out)
    print(json.dumps(rows,allow_nan=False))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--decoder",choices=("original","ordinal"),required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    run(p.parse_args())
