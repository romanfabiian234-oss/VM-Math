"""Complete-sibling paired margin for scratch free-sign story-frame models."""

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

from train_neural_transfer_story_frames import FRAME_WEIGHT, _frame_loss

from train_neural_transfer_story_factorized_v14 import FACTOR_WEIGHT, _factor_loss

SCHEMA = "vm-neural-transfer-story-raw-pairs-v16"
ARMS = ("paired", "detached")
PAIR_WEIGHT = .25
MARGIN = 1.0
MIN_ACTIVE_PER_BATCH = 4


def _groups(rows, raw_groups):
    checked = []
    covered = []
    for desc in raw_groups:
        left, right = desc["left"], desc["right"]
        if (type(left) is not int or type(right) is not int or not 0 <= left < len(rows)
                or not 0 <= right < len(rows) or left == right
                or any(rows[j]["parent"] != desc["parent"] for j in (left, right))
                or type(desc["active"]) is not bool):
            raise ValueError("malformed paired TRAIN grouping")
        if desc["active"]:
            a, b = rows[left]["plan"], rows[right]["plan"]
            if not a or not b or a[2::2] != b[2::2] or not any(
                    a[k] in (-1, 1) and b[k] == -a[k] for k in (1, 3)):
                raise ValueError("active pair lacks a physical genuine +/- exchange")
        covered.extend((left, right))
        checked.append((left, right, bool(desc["active"])))
    if sorted(covered) != list(range(len(rows))) or len({d["parent"] for d in raw_groups}) != len(checked):
        raise ValueError("TRAIN pair coverage is not exact")
    return checked


def _draw(groups, seed, step):
    n = BATCH_SIZE//2
    active = np.asarray([j for j,g in enumerate(groups) if g[2]])
    if len(active) < MIN_ACTIVE_PER_BATCH or len(groups) < n:
        raise ValueError("insufficient eligible TRAIN groups")
    rng = np.random.default_rng(np.random.SeedSequence([991201, seed, step]))
    chosen = rng.choice(active, MIN_ACTIVE_PER_BATCH, replace=False)
    others = rng.choice(np.setdiff1d(np.arange(len(groups)), chosen), n-len(chosen), replace=False)
    order = rng.permutation(np.concatenate((chosen, others))).tolist()
    idx = np.asarray([j for p in order for j in groups[p][:2]],dtype=np.int64)
    matched = [(2*k,2*k+1) for k,p in enumerate(order) if groups[p][2]]
    return idx, matched


def load_model(path):
    from neural_transfer_story_antisymmetric import Model

    weights, cfg = public_model(Path(path))
    if cfg.get("schema") != SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid neural transfer story checkpoint")
    model = Model("free")
    model.load_state_dict(weights, strict=True)
    return model.eval(), cfg


def fit(a):
    from neural_transfer_story_antisymmetric import Model, collate
    import vm_transfer_pair_sign_data as corpus
    from neural_transfer_story_pair_sign_loss import pair_sign_loss

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu0, wall0 = process_time(), perf_counter()
    raw, descriptors = corpus.training_data(a.seed, parents=a.parents)
    raw = list(raw)
    groups = _groups(raw, descriptors)
    if len({r["id"] for r in raw}) != len(raw) or len({r["parent"] for r in raw}) != a.parents:
        raise ValueError("unexpected TRAIN parent/ID inventory")
    texts = [_public(r) for r in raw]
    targets = torch.tensor([_target(r) for r in raw], dtype=torch.long)
    frames = [r["frame_targets"] for r in raw]
    classes = Counter(targets[:, 0].tolist())
    if set(classes) != {0, 1}:
        raise ValueError("expected both supported and true refusal TRAIN labels")

    order = sha256()
    opportunities = []
    for j in range(1, a.steps + 1):
        idx, selected = _draw(groups, a.seed, j)
        order.update(idx.astype("<i8", copy=False).tobytes())
        opportunities.append(len(selected))
    torch.manual_seed(a.seed)
    model = Model("free")
    coverage = dict(rows=len(raw), parents=a.parents, supported=classes[1], refusal=classes[0],
                    active_parent_groups=sum(g[2] for g in groups), sampled_active_pairs=sum(opportunities),
                    min_sampled_active=min(opportunities), max_sampled_active=max(opportunities),
                    step_operations={str(k): v for k, v in
                                     sorted(Counter(targets[:, -2:][targets[:, 0].bool()].flatten().tolist()).items())})
    cfg = dict(schema=SCHEMA, arm=a.arm, seed=a.seed, parents=a.parents, steps=a.steps,
               threads=a.threads, lr=.003, weight_decay=.01, batch_size=BATCH_SIZE,
               coverage=coverage, auxiliary_weight=AUX_WEIGHT, frame_weight=FRAME_WEIGHT,
               factor_weight=FACTOR_WEIGHT, pair_weight=PAIR_WEIGHT, pair_margin=MARGIN,
               model_arm="free", min_active_pairs=MIN_ACTIVE_PER_BATCH,
               pair_groups_sha256=_sha(_json(descriptors)),
               pair_code_sha256=_sha(Path(__file__).with_name("neural_transfer_story_pair_sign_loss.py").read_bytes()),
               frame_targets_sha256=_sha(_json(frames)), data_sha256=_sha(_json(raw)), input_sha256=_sha(_json(texts)),
               targets_sha256=_sha(targets.numpy().astype("<i8").tobytes()), order_sha256=order.hexdigest(),
               code_sha256=_sha(Path(__file__).read_bytes()),
               runtime_sha256=_sha(Path(__file__).with_name("neural_transfer_story_antisymmetric.py").read_bytes()),
               factorized_runtime_sha256=_sha(Path(__file__).with_name("neural_transfer_story_factorized.py").read_bytes()),
               factor_loss_sha256=_sha(Path(__file__).with_name("train_neural_transfer_story_factorized_v14.py").read_bytes()),
               base_runtime_sha256=_sha(Path(__file__).with_name("neural_transfer_story_frames.py").read_bytes()),
               loss_sha256=_sha(Path(__file__).with_name("train_neural_transfer_story_local_v3.py").read_bytes()),
               base_loss_sha256=_sha(Path(__file__).with_name("train_neural_transfer_story.py").read_bytes()),
               frame_loss_sha256=_sha(Path(__file__).with_name("train_neural_transfer_story_frames.py").read_bytes()),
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
        idx, selected = _draw(groups, a.seed, j)
        batch = collate([texts[i] for i in idx])
        output = model(**batch)
        plan_loss, role_loss, local_target, shared = _derived_loss(output, batch["num_mask"], targets[idx], "joint")
        frame_loss, frame_counts = _frame_loss(output, batch, [frames[i] for i in idx])
        factor_loss, factor_counts = _factor_loss(output, local_target)
        paired, pair_counts = pair_sign_loss(output["sign_logits"], [raw[i]["plan"] for i in idx],
                                            pairs=selected, num_mask=batch["num_mask"], margin=MARGIN, stable_js_weight=0.)
        loss = plan_loss + FRAME_WEIGHT * frame_loss + FACTOR_WEIGHT * factor_loss + (
            PAIR_WEIGHT * paired if a.arm == "paired" else 0 * paired.detach()
        )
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
                                frame_counts=frame_counts, factor_counts=factor_counts,
                                pair_loss=float(paired.detach()), pair_counts=pair_counts,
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
    parser.add_argument("--steps", type=int, default=650)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 12 <= args.parents <= 512 or not 1 <= args.steps <= 650:
        parser.error("bounded neural transfer story TRAIN fit")
    print(json.dumps(fit(args), indent=2, allow_nan=False))
