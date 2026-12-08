"""Fit matched story-to-plan neural policies without executing arithmetic."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import resource
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save
from portable_optimizer import public_model

SCHEMA = "vm-neural-transfer-story-v1"
ARMS = ("relational", "lexical")
POINTERS = ("initial", "event1", "event2")
OPERATIONS = ("op1", "op2")
BATCH_SIZE = 24
IGNORE = -100


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(blob):
    return sha256(blob).hexdigest()


def _public(row):
    text = row["text"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("missing visible story")
    return text


def _target(row):
    raw = row["plan"]
    if row["status"] == "unknown" and raw is None and row["answer"] is None:
        return (0, *(IGNORE for _ in (*POINTERS, *OPERATIONS)))
    if (row["status"] != "unique" or type(row["answer"]) is not int
            or not isinstance(raw, (list, tuple)) or len(raw) != 5):
        raise ValueError("mismatched supervised answerability/plan")
    initial, op1, event1, op2, event2 = raw
    pointers = (initial, event1, event2)
    ops = (op1, op2)
    n = len(re.findall(r"[0-9]+", _public(row)))
    if any(type(i) is not int or not 0 <= i < n for i in pointers):
        raise ValueError("invalid physical plan pointer")
    if any(type(op) is not int or op not in (-1, 0, 1) for op in ops):
        raise ValueError("invalid typed plan operation")
    return (1, *pointers, *(op + 1 for op in ops))


def _network(arm):
    from neural_transfer_story import Model

    return Model(arm=arm)


def load_model(path):
    weights, cfg = public_model(Path(path))
    if cfg.get("schema") != SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid neural transfer story checkpoint")
    model = _network(cfg["arm"])
    model.load_state_dict(weights, strict=True)
    return model.eval(), cfg


def _stats_loss(outputs, target):
    n = len(target)
    answers = outputs["answerable"]
    if answers.shape != (n, 2):
        raise ValueError("invalid answerable head shape")
    validity = F.cross_entropy(answers, target[:, 0])
    available = target[:, 0].bool()
    pointer_losses, op_losses = [], []
    full_plan = available.clone()
    for idx, name in enumerate((*POINTERS, *OPERATIONS), 1):
        logits = outputs[name]
        if (logits.ndim != 2 or logits.shape[0] != n or logits.shape[1] < 1
                or (name in OPERATIONS and logits.shape[1] != 3)):
            raise ValueError(f"invalid plan head {name!r} logits")
        labels = target[:, idx]
        observed = labels[available]
        if torch.any((observed < 0) | (observed >= logits.shape[1])):
            raise ValueError(f"physical label outside model candidates in {name!r}")
        hit = logits.argmax(-1) == labels
        full_plan &= hit
        loss = (F.cross_entropy(logits, labels, ignore_index=IGNORE, reduction="sum")
                / available.sum().clamp_min(1))
        (pointer_losses if name in POINTERS else op_losses).append(loss)
    pointer = torch.stack(pointer_losses).mean()
    operation = torch.stack(op_losses).mean()
    accept = answers.argmax(-1) == 1
    decision = accept == available
    return (validity + pointer + operation, validity, pointer, operation,
            decision, full_plan, available, accept)


def fit(a):
    from neural_transfer_story import collate
    import vm_neural_transfer_story_data as corpus

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu0, wall0 = process_time(), perf_counter()
    raw = list(corpus.training_rows(a.seed, parents=a.parents))
    if len({r["id"] for r in raw}) != len(raw) or len({r["parent"] for r in raw}) != a.parents:
        raise ValueError("unexpected TRAIN parent/ID inventory")
    texts = [_public(r) for r in raw]
    targets = torch.tensor([_target(r) for r in raw], dtype=torch.long)
    classes = Counter(targets[:, 0].tolist())
    if set(classes) != {0, 1}:
        raise ValueError("expected both supported and true refusal TRAIN labels")

    def draw(step):
        return np.random.default_rng(np.random.SeedSequence([341919, a.seed, step])).integers(
            0, len(raw), BATCH_SIZE
        )

    order = sha256()
    for j in range(1, a.steps + 1):
        order.update(draw(j).astype("<i8", copy=False).tobytes())
    torch.manual_seed(a.seed)
    model = _network(a.arm)
    coverage = dict(rows=len(raw), parents=a.parents, supported=classes[1], refusal=classes[0],
                    step_operations={str(k): v for k, v in
                                     sorted(Counter(targets[:, -2:][targets[:, 0].bool()].flatten().tolist()).items())})
    cfg = dict(schema=SCHEMA, arm=a.arm, seed=a.seed, parents=a.parents, steps=a.steps,
               threads=a.threads, lr=.003, weight_decay=.01, batch_size=BATCH_SIZE,
               coverage=coverage, data_sha256=_sha(_json(raw)), input_sha256=_sha(_json(texts)),
               targets_sha256=_sha(targets.numpy().astype("<i8").tobytes()), order_sha256=order.hexdigest(),
               code_sha256=_sha(Path(__file__).read_bytes()),
               runtime_sha256=_sha(Path(__file__).with_name("neural_transfer_story.py").read_bytes()),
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
    for j in range(start + 1, a.steps + 1):
        idx = draw(j)
        batch = collate([texts[i] for i in idx])
        loss, valid, pointer, operation, decision, plan, eligible, accept = _stats_loss(
            model(**batch), targets[idx]
        )
        if not torch.isfinite(loss):
            raise ValueError("non-finite plan training loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if j % 100 == 0 or j == a.steps:
            ct, cw = process_time(), perf_counter()
            history.append(dict(step=j, loss=float(loss.detach()), answerable_loss=float(valid.detach()),
                                pointer_loss=float(pointer.detach()), op_loss=float(operation.detach()),
                                eligibility_exact=int(decision.sum()), eligibility_total=len(decision),
                                plan_exact=int(plan.sum()), plan_accepted_exact=int((plan & accept).sum()),
                                plan_total=int(eligible.sum()), segment_cpu=ct-c, segment_wall=cw-w))
            save(checkpoint, dict(step=j, model=model.state_dict(), optimizer=opt.state_dict(),
                                  rng=torch.get_rng_state(), history=history, contract=cfg))
            print(json.dumps(history[-1], allow_nan=False), flush=True)
            c, w = ct, cw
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
    if not 8 <= args.parents <= 512 or not 1 <= args.steps <= 1600:
        parser.error("bounded neural transfer story TRAIN fit")
    print(json.dumps(fit(args), indent=2, allow_nan=False))
