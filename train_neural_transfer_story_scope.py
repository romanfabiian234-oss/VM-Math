"""Matched neural answerability: entity/state scope versus pooled context."""

import argparse
from collections import Counter
from hashlib import sha256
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

from train_neural_transfer_story import BATCH_SIZE, _json, _public, _sha

SCHEMA = "vm-neural-transfer-story-scope-v1"
ARMS = ("scoped", "pooled")


def load_model(path):
    from neural_transfer_story_scope import Model

    weights, cfg = public_model(Path(path))
    if cfg.get("schema") != SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid neural transfer story checkpoint")
    model = Model(cfg["arm"])
    model.load_state_dict(weights, strict=True)
    return model.eval(), cfg


def _target(row):
    status = row["status"]
    if status not in ("unique", "unknown"):
        raise ValueError("unexpected answerability label")
    return int(status == "unique")


def _answerability(output, size):
    z = output["answerable"] if isinstance(output, dict) else output
    if z.shape != (size, 2) or not torch.isfinite(z).all():
        raise ValueError("answerability logits not finite or not [B,2]")
    return z


@torch.inference_mode()
def score_text(model, text):
    """Raw two-way logits and score margin, without a fitted threshold."""
    from neural_transfer_story_scope import collate

    logits = _answerability(model(**collate([text])), 1)[0]
    result = logits.tolist()
    return dict(scores=result, support_margin=result[1]-result[0],
                support_probability=float(logits.softmax(-1)[1]))


def fit(a):
    from neural_transfer_story_scope import Model, collate
    import vm_neural_transfer_scope_data as corpus

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu0, wall0 = process_time(), perf_counter()
    raw = list(corpus.training_rows(a.seed, parents=a.parents))
    if len({r["id"] for r in raw}) != len(raw) or len({r["parent"] for r in raw}) != a.parents:
        raise ValueError("unexpected TRAIN parent/ID inventory")
    texts = [_public(r) for r in raw]
    targets = torch.tensor([_target(r) for r in raw], dtype=torch.long)
    classes = Counter(targets.tolist())
    if classes[0] != classes[1] or set(classes) != {0, 1}:
        raise ValueError("expected both supported and true refusal TRAIN labels")

    grouped = {}
    for index, row in enumerate(raw):
        grouped.setdefault(row["parent"], []).append(index)
    pairs = []
    for indices in grouped.values():
        if len(indices) != 2 or sorted(targets[indices].tolist()) != [0, 1]:
            raise ValueError("unexpected answerability pair labels")
        pairs.append(indices)
    pairs = np.asarray(pairs, dtype=np.int64)

    def draw(step):
        rng = np.random.default_rng(np.random.SeedSequence([735301, a.seed, step]))
        ids = rng.integers(0, len(pairs), BATCH_SIZE//2)
        # Both query siblings per sampled parent, randomized presentation.
        return rng.permutation(pairs[ids].flatten())

    order = sha256()
    for j in range(1, a.steps + 1):
        order.update(draw(j).astype("<i8", copy=False).tobytes())
    torch.manual_seed(a.seed)
    model = Model(a.arm)
    coverage = dict(rows=len(raw), parents=a.parents, supported=classes[1], refusal=classes[0])
    cfg = dict(schema=SCHEMA, arm=a.arm, seed=a.seed, parents=a.parents, steps=a.steps,
               threads=a.threads, lr=.003, weight_decay=.01, batch_size=BATCH_SIZE,
               recipe="balanced complete sibling minibatches",
               coverage=coverage, data_sha256=_sha(_json(raw)), input_sha256=_sha(_json(texts)),
               targets_sha256=_sha(targets.numpy().astype("<i8").tobytes()), order_sha256=order.hexdigest(),
               code_sha256=_sha(Path(__file__).read_bytes()),
               runtime_sha256=_sha(Path(__file__).with_name("neural_transfer_story_scope.py").read_bytes()),
               generator_sha256=_sha(Path(corpus.__file__).read_bytes()),
               initial_sha256=_sha(b"".join(x.detach().numpy().tobytes() for x in model.state_dict().values())),
               parameters=sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True, exist_ok=True)
    checkpoint = a.out / "resume.pt"
    if a.resume:
        prev = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if prev["contract"] != cfg or not 0 < prev["step"] <= a.steps:
            raise ValueError("changed neural transfer story fit contract")
        model.load_state_dict(prev["model"])
        opt.load_state_dict(prev["optimizer"])
        start, history = prev["step"], prev["history"]
        if "rng" in prev:
            torch.set_rng_state(prev["rng"])
    else:
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        start, history = 0, []
    prior_cpu = sum(item["segment_cpu"] for item in history)
    prior_wall = sum(item["segment_wall"] for item in history)
    c, w = cpu0, wall0
    segment_start = start
    for j in range(start + 1, a.steps + 1):
        idx = draw(j)
        batch = collate([texts[i] for i in idx])
        logits = _answerability(model(**batch), len(idx))
        y = targets[idx]
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if j % 100 == 0 or j == a.steps:
            ct, cw = process_time(), perf_counter()
            hit = logits.argmax(-1) == y
            supported = y.bool()
            history.append(dict(step=j, loss=float(loss.detach()), eligibility_exact=int(hit.sum()),
                                eligibility_total=len(hit), supported_exact=int((hit & supported).sum()),
                                supported_total=int(supported.sum()),
                                refusal_exact=int((hit & ~supported).sum()), refusal_total=int((~supported).sum()),
                                segment_cpu=ct-c, segment_wall=cw-w, segment_steps=j-segment_start,
                                examples_processed=(j-segment_start)*BATCH_SIZE,
                                examples_per_wall_second=(j-segment_start)*BATCH_SIZE/max(cw-w, 1e-9),
                                equivalent_epochs=j*BATCH_SIZE/len(raw),
                                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
            save(checkpoint, dict(step=j, model=model.state_dict(), optimizer=opt.state_dict(),
                                  rng=torch.get_rng_state(), history=history, contract=cfg))
            print(json.dumps(history[-1], allow_nan=False), flush=True)
            c, w, segment_start = ct, cw, j
    weight = a.out / "weights.npz"
    tmp = weight.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, metadata=np.asarray(json.dumps(cfg, sort_keys=True)),
                            **{k: v.detach().numpy() for k, v in model.state_dict().items()})
    tmp.replace(weight)
    result = dict(config=cfg, results=coverage, steps=a.steps, starting_step=start, history=history,
                  weights_sha256=_sha(weight.read_bytes()), cpu_seconds=prior_cpu+process_time()-cpu0,
                  wall_seconds=prior_wall+perf_counter()-wall0,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    tmp = a.out / "result.tmp"
    tmp.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(a.out / "result.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(37, 83), required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--parents", type=int, default=256)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 8 <= args.parents <= 512 or not 1 <= args.steps <= 1200:
        parser.error("bounded neural transfer story TRAIN fit")
    print(json.dumps(fit(args), indent=2, allow_nan=False))
