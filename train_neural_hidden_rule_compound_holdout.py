"""Hold out atomic layouts and literal arms during coordinate-split training."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save
from portable_optimizer import public_model

import train_neural_hidden_rule_atoms as original
import train_neural_hidden_rule_ordinal_atoms as ordinal
from train_neural_hidden_rule_atoms import BATCH, CLASSES, _checked_data, _json, _sha

DECODERS = {"original": original, "ordinal": ordinal}


@torch.inference_mode()
def _audit(model, points, held_guards, held_arms):
    """Compare against independent exact runtime in each supervision stratum."""
    from vm_hidden_rule_program_data import _routes

    refs = [[_routes(g, point) for g in range(54)] for point in points]
    truth = [[int(flag) for flag, _ in row] for row in refs]
    values = [[[v - CLASSES[0] for v in arms] for _, arms in row] for row in refs]
    x, expected_g, expected_v = _checked_data(points, (truth, values))
    guards = torch.tensor(held_guards, dtype=torch.bool)
    arms = torch.tensor(held_arms, dtype=torch.bool)
    selections = {
        "seen_guards": (0, ~guards), "held_guards": (0, guards),
        "seen_arms_seen_guard_layouts": (1, (~guards)[:, None] & (~arms)[None, :]),
        "seen_arms_held_guard_layouts": (1, guards[:, None] & (~arms)[None, :]),
        "held_arms_seen_guard_layouts": (1, (~guards)[:, None] & arms[None, :]),
        "held_arms_held_guard_layouts": (1, guards[:, None] & arms[None, :]),
    }
    totals = {k: {"exact": 0, "total": int(mask.sum()) * len(x), "all_atoms_exact_points": 0}
              for k, (_, mask) in selections.items()}
    model.eval()
    for p, exp_g, exp_v in zip(x.split(BATCH), expected_g.split(BATCH),
                              expected_v.split(BATCH), strict=True):
        g, v = model(p)
        if (g.shape != exp_g.shape or v.shape != (*exp_v.shape, len(CLASSES))
                or not torch.isfinite(g).all() or not torch.isfinite(v).all()):
            raise ValueError("invalid compound-audit logits")
        hit = ((g > 0) == exp_g.bool(), v.argmax(-1) == exp_v)
        for name, (index, mask) in selections.items():
            cells = hit[index][:, mask]
            totals[name]["exact"] += int(cells.sum())
            totals[name]["all_atoms_exact_points"] += int(cells.all(-1).sum())
    return dict(points=len(x), points_sha256=_sha(_json(x.tolist())), **totals)


def fit(a):
    import vm_hidden_rule_atoms_data as corpus
    import vm_hidden_rule_compound_split as split

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    t0, w0 = process_time(), perf_counter()
    cube = tuple(product(range(-2, 3), repeat=3))
    expected = tuple(p for p in cube if max(map(abs, p)) < 2)
    raw = tuple(corpus.training_points(a.seed, exclude_shell=True))
    if set(raw) != set(expected) or len(raw) != 27:
        raise ValueError("unexpected TRAIN interior coverage")
    x, all_guards, all_values = _checked_data(raw, corpus.labels(raw))
    held_guards = [split.held_guard(j) for j in range(54)]
    held_arms = [split.held_arm(j) for j in range(8)]
    if sum(held_guards) != 15 or sum(held_arms) != 3:
        raise ValueError("changed declared compound split")
    gi = torch.tensor([j for j in range(54) if not held_guards[j]])
    ai = torch.tensor([j for j in range(8) if not held_arms[j]])
    # Only non-withheld guard layouts and nonliteral arm outputs survive here.
    guards = all_guards.index_select(1, gi)
    # Also omit the guard-axis held cells from the arm loss; due to physical
    # role sharing, they are redundant with surviving layouts in that role.
    values = all_values.index_select(1, gi).index_select(2, ai)
    del all_guards, all_values

    def draw(step):
        return np.random.default_rng(np.random.SeedSequence([501331, a.seed, step])).integers(
            0, len(x), BATCH
        )

    order = sha256()
    for j in range(1, a.steps + 1):
        order.update(draw(j).astype("<i8", copy=False).tobytes())
    torch.manual_seed(a.seed)
    decoder = DECODERS[a.decoder]
    model = decoder.AtomicRuleModel()
    value_bins, value_counts = np.unique(values.numpy(), return_counts=True)
    coverage = dict(points=len(x), cube_points=len(cube), cube_unseen=len(cube)-len(x),
                    split="interior-only + structural atoms", guard_targets=guards.numel(), value_targets=values.numel(),
                    positive_guard_targets=int(guards.sum()),
                    value_histogram={str(int(k + CLASSES[0])): int(v)
                                     for k, v in zip(value_bins, value_counts, strict=True)})
    cfg = dict(schema=decoder.SCHEMA, decoder=a.decoder, compound_holdout=True, seed=a.seed, steps=a.steps, threads=a.threads, batch_size=BATCH,
               lr=.003, weight_decay=.01, values=list(CLASSES), coverage=coverage,
               exclude_shell=True, held_guard_ids=[j for j in range(54) if held_guards[j]],
               held_arm_ids=[j for j in range(8) if held_arms[j]],
               data_sha256=_sha(_json(x.tolist())),
               targets_sha256=_sha(guards.numpy().astype("<f4").tobytes()
                                   + values.numpy().astype("<i8").tobytes()),
               order_sha256=order.hexdigest(),
               code_sha256=_sha(Path(__file__).read_bytes()),
               generator_sha256=_sha(Path(corpus.__file__).read_bytes()),
               split_sha256=_sha(Path(split.__file__).read_bytes()),
               decoder_sha256=_sha(Path(decoder.__file__).read_bytes()),
               initial_sha256=_sha(b"".join(p.detach().numpy().tobytes() for p in model.state_dict().values())),
               parameters=sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True, exist_ok=True)
    checkpoint = a.out / "resume.pt"
    if a.resume:
        prior = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if prior["contract"] != cfg or not 0 < prior["step"] <= a.steps:
            raise ValueError("changed atom fit contract")
        model.load_state_dict(prior["model"])
        opt.load_state_dict(prior["optimizer"])
        start, history = prior["step"], prior["history"]
    else:
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        start, history = 0, []
    prior_cpu = sum(item["segment_cpu"] for item in history)
    prior_wall = sum(item["segment_wall"] for item in history)
    t, w = t0, w0
    for j in range(start + 1, a.steps + 1):
        idx = draw(j)
        expected_g, expected_v = guards[idx], values[idx]
        g, v = model(x[idx])
        g = g.index_select(1, gi)
        v = v.index_select(1, gi).index_select(2, ai)
        guard_loss = F.binary_cross_entropy_with_logits(g, expected_g)
        value_loss = F.cross_entropy(v.flatten(0, -2), expected_v.flatten())
        loss = guard_loss + value_loss
        if not torch.isfinite(loss):
            raise ValueError("nonfinite supervised atom loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.)
        opt.step()
        if j % 100 == 0 or j == a.steps:
            ct, cw = process_time(), perf_counter()
            history.append(dict(step=j, loss=float(loss.detach()), guard_loss=float(guard_loss.detach()),
                                value_loss=float(value_loss.detach()),
                                guard_exact=int(((g > 0) == expected_g.bool()).sum()),
                                guard_total=g.numel(), value_exact=int((v.argmax(-1) == expected_v).sum()),
                                value_total=expected_v.numel(), segment_cpu=ct-t, segment_wall=cw-w))
            save(checkpoint, dict(step=j, model=model.state_dict(), optimizer=opt.state_dict(),
                                  history=history, contract=cfg))
            print(json.dumps(history[-1], allow_nan=False), flush=True)
            t, w = ct, cw
    weight = a.out / "weights.npz"
    tmp = weight.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, metadata=np.asarray(json.dumps(cfg, sort_keys=True)),
                            **{k: v.detach().numpy() for k, v in model.state_dict().items()})
    tmp.replace(weight)
    seen = _audit(model, raw, held_guards, held_arms)
    unseen = _audit(model, tuple(p for p in cube if max(map(abs, p)) == 2), held_guards, held_arms)
    result = dict(config=cfg, results={**coverage, "seen_atom_audit": seen, "unseen_shell_atom_audit": unseen}, steps=a.steps, starting_step=start, history=history,
                  weights_sha256=_sha(weight.read_bytes()), cpu_seconds=prior_cpu+process_time()-t0,
                  wall_seconds=prior_wall+perf_counter()-w0,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    tmp = a.out / "result.tmp"
    tmp.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(a.out / "result.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(37, 83), required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--decoder", choices=tuple(DECODERS), required=True)
    args = parser.parse_args()
    if not 1 <= args.steps <= 1000:
        parser.error("bounded atom TRAIN fit")
    print(json.dumps(fit(args), indent=2, allow_nan=False))
