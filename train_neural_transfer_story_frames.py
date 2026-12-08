"""Matched entity-frame span supervision on scratch VM-Math story pointers."""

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

from learned_arithmetic_chain import save
from portable_optimizer import public_model

from train_neural_transfer_story import BATCH_SIZE, IGNORE, _json, _public, _sha, _target
from train_neural_transfer_story_local_v3 import AUX_WEIGHT, _derived_loss

SCHEMA = "vm-neural-transfer-story-frames-v1"
ARMS = ("linked", "unlinked")
FRAME_WEIGHT = .30


def _set_mask(targets, batch):
    """Create checked gold masks on public physical tokens only."""
    story = batch["actor_mask"]
    number = batch["num_mask"]
    query = torch.zeros_like(story)
    source = torch.zeros_like(number[:, :, None] & story[:, None, :])
    target = torch.zeros_like(source)

    def checked(indices, row):
        if (not isinstance(indices, (tuple, list))
                or any(type(i) is not int or not 0 <= i < story.shape[1] or not bool(story[row, i])
                       for i in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError("invalid physical entity span within story")
        return list(indices)

    for j, row in enumerate(targets):
        query[j, checked(row["question"], j)] = True
        positions = torch.where(number[j])[0].tolist()
        for name, out in (("source", source), ("target", target)):
            if len(row[name]) != len(positions):
                raise ValueError("frame supervision must preserve numeral inventory")
            for k, values in zip(positions, row[name], strict=True):
                out[j, k, checked(values, j)] = True
    return (query, source, target), (story, number[..., None] & story[:, None, :],
                                    number[..., None] & story[:, None, :])


def _marginal(logits, targets, visible):
    if logits.shape != targets.shape or logits.shape != visible.shape:
        raise ValueError("frame supervision logits and public token masks disagree")
    have = targets.any(-1)
    # Rows with no appropriate target contribute zero; dummy index keeps
    # logsumexp with an empty numerator/denominator differentiable.
    dummy = torch.zeros_like(targets)
    dummy[..., 0] = ~have
    if not torch.isfinite(logits[visible]).all():
        raise ValueError("nonfinite public entity-mention score")
    clean = logits.masked_fill(dummy, 0.)
    normal = clean.masked_fill(~(visible | dummy), -torch.inf).logsumexp(-1)
    compatible = clean.masked_fill(~(targets | dummy), -torch.inf).logsumexp(-1)
    loss = ((normal-compatible) * have).sum() / have.sum().clamp_min(1)
    top = clean.masked_fill(~(visible | dummy), -torch.inf).argmax(-1)
    exact = (targets.gather(-1, top[..., None]).squeeze(-1) & have).sum()
    return loss, int(exact), int(have.sum())


def _frame_loss(output, batch, targets):
    gold, allowed = _set_mask(targets, batch)
    heads = ("query_logits", "source_logits", "target_logits")
    stats = [_marginal(output[key], g, a) for key, g, a in zip(heads, gold, allowed, strict=True)]
    loss = torch.stack([v[0] for v in stats]).mean()
    return loss, {k: {"exact": v[1], "total": v[2]} for k, v in zip(heads, stats, strict=True)}


def load_model(path):
    from neural_transfer_story_frames import Model

    weights, cfg = public_model(Path(path))
    if cfg.get("schema") != SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid neural transfer story checkpoint")
    model = Model()
    model.load_state_dict(weights, strict=True)
    return model.eval(), cfg


def fit(a):
    from neural_transfer_story_frames import Model, collate
    import vm_neural_transfer_story_frame_data as corpus

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu0, wall0 = process_time(), perf_counter()
    raw = list(corpus.training_rows(a.seed, parents=a.parents))
    if len({r["id"] for r in raw}) != len(raw) or len({r["parent"] for r in raw}) != a.parents:
        raise ValueError("unexpected TRAIN parent/ID inventory")
    texts = [_public(r) for r in raw]
    targets = torch.tensor([_target(r) for r in raw], dtype=torch.long)
    frames = [r["frame_targets"] for r in raw]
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
               coverage=coverage, auxiliary_weight=AUX_WEIGHT, frame_weight=FRAME_WEIGHT,
               frame_targets_sha256=_sha(_json(frames)), data_sha256=_sha(_json(raw)), input_sha256=_sha(_json(texts)),
               targets_sha256=_sha(targets.numpy().astype("<i8").tobytes()), order_sha256=order.hexdigest(),
               code_sha256=_sha(Path(__file__).read_bytes()),
               runtime_sha256=_sha(Path(__file__).with_name("neural_transfer_story_frames.py").read_bytes()),
               loss_sha256=_sha(Path(__file__).with_name("train_neural_transfer_story_local_v3.py").read_bytes()),
               base_loss_sha256=_sha(Path(__file__).with_name("train_neural_transfer_story.py").read_bytes()),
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
        output = model(**batch)
        plan_loss, role_loss, local_target, shared = _derived_loss(output, batch["num_mask"], targets[idx], "joint")
        frame_loss, frame_counts = _frame_loss(output, batch, [frames[i] for i in idx])
        loss = plan_loss + (FRAME_WEIGHT * frame_loss if a.arm == "linked" else 0 * frame_loss.detach())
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
                                local_aux_loss=float(role_loss.detach()), frame_aux_loss=float(frame_loss.detach()),
                                frame_counts=frame_counts,
                                local_role_exact=int((output["role_logits"].argmax(-1) == local_target).sum()),
                                local_role_total=int((local_target != IGNORE).sum()),
                                eligibility_exact=int(decision.sum()), eligibility_total=len(decision),
                                plan_exact=int(plan.sum()), plan_accepted_exact=int((plan & accept).sum()),
                                plan_total=int(eligible.sum()), segment_cpu=ct-c, segment_wall=cw-w,
                                segment_steps=j-segment_start,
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
    if not 8 <= args.parents <= 512 or not 1 <= args.steps <= 1000:
        parser.error("bounded neural transfer story TRAIN fit")
    print(json.dumps(fit(args), indent=2, allow_nan=False))
