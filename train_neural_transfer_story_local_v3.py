"""Matched auxiliary local-role supervision under a shared distinct-plan decoder."""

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

from learned_arithmetic_chain import save
from portable_optimizer import public_model

from torch.nn import functional as F

from train_neural_transfer_story import BATCH_SIZE, IGNORE, _json, _public, _sha, _stats_loss, _target

SCHEMA = "vm-neural-transfer-story-local-v3"
ARMS = ("joint", "factorized")
AUX_WEIGHT = .35


def _derived_loss(output, numbers, labels, arm):
    """Role supervision derives from the same exact plan as all shared losses."""
    z = output["role_logits"]
    if z.ndim != 3 or z.shape != (*numbers.shape, 8) or z.shape[0] != len(labels):
        raise ValueError("invalid role logits shape")
    if numbers.dtype != torch.bool:
        raise ValueError("numeric padding mask must be boolean")
    groups = (z[..., 2:5], z[..., 5:8])
    pointer = [z[..., 1], *(a.logsumexp(-1) for a in groups)]
    p = [a.masked_fill(~numbers, -1e9) for a in pointer]
    op = [a.masked_fill(~numbers[..., None], -1e9).logsumexp(1) for a in groups]
    derived = dict(answerable=output["answerable"], initial=p[0],
                   event1=p[1], event2=p[2], op1=op[0], op2=op[1])
    shared = _stats_loss(derived, labels)
    live = labels[:, 0].bool()
    aux = torch.full_like(numbers, IGNORE, dtype=torch.long)
    aux[numbers & live[:, None]] = 0
    if live.any():
        picks = labels[live, 1:4]
        batch = torch.arange(len(labels), device=labels.device)[live]
        distinct = ((picks[:, 0] != picks[:, 1]) & (picks[:, 0] != picks[:, 2])
                    & (picks[:, 1] != picks[:, 2]))
        if not bool(distinct.all()) or not bool(numbers[batch[:, None], picks].all()):
            raise ValueError("not a distinct live physical plan")
        aux[batch, picks[:, 0]] = 1
        aux[batch, picks[:, 1]] = 2 + labels[live, 4]
        aux[batch, picks[:, 2]] = 5 + labels[live, 5]
    role_loss = (F.cross_entropy(z.flatten(0, 1), aux.flatten(), ignore_index=IGNORE, reduction="sum")
                 / (aux != IGNORE).sum().clamp_min(1))
    objective = shared[0] + (AUX_WEIGHT * role_loss if arm == "joint" else 0 * role_loss.detach())
    return objective, role_loss, aux, shared


def load_model(path):
    from neural_transfer_story_local_roles import Model

    weights, cfg = public_model(Path(path))
    if cfg.get("schema") != SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid neural transfer story checkpoint")
    model = Model()
    model.load_state_dict(weights, strict=True)
    return model.eval(), cfg


def fit(a):
    from neural_transfer_story_local_roles import Model, collate
    import vm_neural_transfer_story_expanded_data as corpus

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
    model = Model()
    coverage = dict(rows=len(raw), parents=a.parents, supported=classes[1], refusal=classes[0],
                    step_operations={str(k): v for k, v in
                                     sorted(Counter(targets[:, -2:][targets[:, 0].bool()].flatten().tolist()).items())})
    cfg = dict(schema=SCHEMA, arm=a.arm, seed=a.seed, parents=a.parents, steps=a.steps,
               threads=a.threads, lr=.003, weight_decay=.01, batch_size=BATCH_SIZE,
               coverage=coverage, auxiliary_weight=AUX_WEIGHT, data_sha256=_sha(_json(raw)), input_sha256=_sha(_json(texts)),
               targets_sha256=_sha(targets.numpy().astype("<i8").tobytes()), order_sha256=order.hexdigest(),
               code_sha256=_sha(Path(__file__).read_bytes()),
               runtime_sha256=_sha(Path(__file__).with_name("neural_transfer_story_local_roles.py").read_bytes()),
               loss_sha256=_sha(Path(__file__).with_name("train_neural_transfer_story.py").read_bytes()),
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
        output = model(**batch)
        loss, role_loss, local_target, shared = _derived_loss(output, batch["num_mask"], targets[idx], a.arm)
        _, valid, pointer, operation, decision, plan, eligible, accept = shared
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
                                local_aux_loss=float(role_loss.detach()),
                                local_role_exact=int((output["role_logits"].argmax(-1) == local_target).sum()),
                                local_role_total=int((local_target != IGNORE).sum()),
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
