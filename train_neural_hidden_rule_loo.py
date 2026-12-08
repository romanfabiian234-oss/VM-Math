"""Matched leave-one-observation-out neural training; exact checks are offline."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
import torch
from torch.nn import functional as F

from learned_arithmetic_chain import save
from train_neural_hidden_rule import BATCH, SCHEMA, VALUES, HiddenRuleModel, collate, encode_row
from vm_hidden_rule_induction_data import training_rows, version_outputs

ARMS = ("loo", "control")
AUXILIARY_BATCH = 20


def _hash(raw):
    return sha256(json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def certified_reconstructions(rows):
    """Observe all but one demo; accept only individually exactly inferable targets."""
    original = {(tuple(sorted((tuple(x), y) for x, y in r["demos"])), tuple(r["query"])) for r in rows}
    seen = set()
    result = []
    stats = Counter()
    for row in rows:
        demos = row["demos"]
        if len(demos) <= 4:
            stats["too_few_observations"] += 1
            continue
        if row["status"] == "contradictory":
            stats["contradictory_source"] += 1
            continue
        for i, (query, answer) in enumerate(demos):
            visible = demos[:i] + demos[i+1:]
            key = (tuple(sorted((tuple(x), y) for x, y in visible)), tuple(query))
            if key in original or key in seen:
                stats["duplicate_public_input"] += 1
                continue
            seen.add(key)
            if version_outputs(visible, query) != (answer,):
                stats["not_certified"] += 1
                continue
            result.append(dict(demos=visible, query=query, answer=answer))
            stats["certified"] += 1
    return result, dict(stats)


def fit(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    c, w = process_time(), perf_counter()
    raw = training_rows(a.seed, parents=a.parents)
    dest, coverage = certified_reconstructions(raw)
    if len(dest) < 50:
        raise ValueError("insufficient distinct certified reconstructions")
    ordinary = [encode_row(r, supervised=True) for r in raw]
    aux = [encode_row(r, supervised=True) for r in dest]
    coverage.update(n_train=len(ordinary), parents=a.parents,
                    target_histogram=dict(Counter(r[-1] for r in aux)))
    torch.manual_seed(a.seed)
    model = HiddenRuleModel()
    def select(step, slot, n, count):
        return np.random.default_rng(np.random.SeedSequence([169037, a.seed, slot, step])).integers(0, n, count)
    cfg = dict(schema=SCHEMA, arm="full", loo_arm=a.arm, seed=a.seed, lr=.003, weight_decay=.01,
               threads=a.threads, steps=a.steps, values=list(VALUES), auxiliary_weight=.5,
               main_batch_size=BATCH, aux_batch_size=AUXILIARY_BATCH,
               train_sha256=_hash(raw), loo_sha256=_hash(dest),
               parameters=sum(p.numel() for p in model.parameters()),
               code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
               initial_sha256=sha256(b"".join(p.detach().numpy().tobytes()
                                              for p in model.state_dict().values())).hexdigest())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True, exist_ok=True)
    checkpoint = a.out / "resume.pt"
    if a.resume:
        z = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if z["contract"] != cfg or not 0 < z["step"] <= a.steps:
            raise ValueError("changed leave-one-observation-out contract")
        model.load_state_dict(z["model"], strict=True)
        opt.load_state_dict(z["optimizer"])
        start, history = z["step"], z["history"]
    elif checkpoint.exists():
        raise FileExistsError(checkpoint)
    else:
        start, history = 0, []
    old_cpu = sum(v["segment_cpu"] for v in history)
    old_wall = sum(v["segment_wall"] for v in history)
    c0, w0 = c, w
    for step in range(start + 1, a.steps + 1):
        ordinary_indices = select(step, 0, len(ordinary), BATCH)
        auxiliary_indices = select(step, 1, len(aux), AUXILIARY_BATCH)
        b = collate([ordinary[i] for i in ordinary_indices] + [aux[i] for i in auxiliary_indices])
        z = model(*b[:-1])
        primary = F.cross_entropy(z[:BATCH], b[-1][:BATCH])
        secondary = F.cross_entropy(z[BATCH:], b[-1][BATCH:])
        loss = primary + cfg["auxiliary_weight"] * (secondary if a.arm == "loo" else secondary.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step % 100 == 0 or step == a.steps:
            cc, ww = process_time(), perf_counter()
            hit = z.argmax(-1) == b[-1]
            history.append(dict(step=step, primary_ce=float(primary.detach()),
                                secondary_ce=float(secondary.detach()),
                                auxiliary_exact=int(hit[BATCH:].sum()), main_exact=int(hit[:BATCH].sum()),
                                segment_cpu=cc-c0, segment_wall=ww-w0))
            save(checkpoint, dict(step=step, model=model.state_dict(), optimizer=opt.state_dict(),
                                  history=history, contract=cfg))
            print(json.dumps(history[-1], allow_nan=False), flush=True)
            c0, w0 = cc, ww
    path = a.out / "weights.npz"
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, metadata=np.asarray(json.dumps(cfg, sort_keys=True)),
                            **{k: v.detach().numpy() for k, v in model.state_dict().items()})
    path.with_suffix(".tmp").replace(path)
    result = dict(config=cfg, results=coverage, steps=a.steps, starting_step=start, history=history,
                  weights_sha256=sha256(path.read_bytes()).hexdigest(), cpu_seconds=old_cpu+process_time()-c,
                  wall_seconds=old_wall+perf_counter()-w, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    tmp = a.out / "result.tmp"
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(a.out / "result.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", required=True, type=int, choices=(37, 83))
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--parents", type=int, default=256)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--threads", type=int, choices=(1, 2), default=1)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if not 32 <= a.parents <= 400 or not 1 <= a.steps <= 1600:
        p.error("experiment exceeds configured recipe bound")
    fit(a)
