"""Matched semantic endpoint replay after the same V9 aligned warmup."""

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

SCHEMA = "vm-neural-transfer-frames-replay-v11"
ARMS = ("aligned", "swapped")
REPLAY_WEIGHT = .20
REPLAY_INTERVAL = 4
REPLAY_BATCH = 16
ATOMIC_PARENTS = 1536


def _warm_start(model, path, seed):
    from io import BytesIO
    from train_neural_transfer_frames_semantic_v9 import SCHEMA as BASE_SCHEMA

    raw = path.read_bytes()
    packet = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    contract, metrics = packet["contract"], packet["warmup_metrics"]
    if (packet["phase"] != "warmup-complete" or contract.get("schema") != BASE_SCHEMA
            or contract.get("arm") != "aligned" or contract.get("seed") != seed
            or contract.get("runtime_sha256") != _sha(
                Path(__file__).with_name("neural_transfer_story_frames.py").read_bytes())
            or contract.get("warmup_parents") != ATOMIC_PARENTS or contract.get("warmup_steps") != 700
            or metrics.get("arm") != "aligned" or metrics.get("seed") != seed
            or metrics.get("steps") != 700):
        raise ValueError("V11 requires the authentic seed-matched completed aligned V9 warmup")
    model.load_state_dict(packet["model"], strict=True)
    actual = _sha(b"".join(p.detach().numpy().tobytes() for p in model.state_dict().values()))
    if actual != metrics["prepared_model_sha256"]:
        raise ValueError("V9 warmup tensor digest mismatch")
    return _sha(raw), actual, metrics["source_cohort"]["raw_sha256"]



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
    from vm_transfer_atomic_semantic_data import atomic_rows
    from neural_transfer_frames_replay import prepare_replay, replay_loss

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
    warmup_sha, start_sha, expected_atomic_sha = _warm_start(model, a.warmup, a.seed)
    atomic = list(atomic_rows(a.seed, parents=ATOMIC_PARENTS, split="train"))
    atomic_sha = _sha(_json(atomic))
    if atomic_sha != expected_atomic_sha:
        raise ValueError("atomic replay source does not match the V9 warmup TRAIN corpus")
    replay = prepare_replay(a.seed)
    coverage = dict(rows=len(raw), parents=a.parents, supported=classes[1], refusal=classes[0],
                    step_operations={str(k): v for k, v in
                                     sorted(Counter(targets[:, -2:][targets[:, 0].bool()].flatten().tolist()).items())})
    cfg = dict(schema=SCHEMA, arm=a.arm, seed=a.seed, parents=a.parents, steps=a.steps,
               threads=a.threads, lr=.003, weight_decay=.01, batch_size=BATCH_SIZE,
               coverage=coverage, auxiliary_weight=AUX_WEIGHT, frame_weight=FRAME_WEIGHT,
               warmup_sha256=warmup_sha, warm_initial_sha256=start_sha,
               atomic_data_sha256=atomic_sha, replay_weight=REPLAY_WEIGHT,
               replay_interval=REPLAY_INTERVAL, replay_batch=REPLAY_BATCH,
               replay_code_sha256=_sha(Path(__file__).with_name("neural_transfer_frames_replay.py").read_bytes()),
               frame_targets_sha256=_sha(_json(frames)), data_sha256=_sha(_json(raw)), input_sha256=_sha(_json(texts)),
               targets_sha256=_sha(targets.numpy().astype("<i8").tobytes()), order_sha256=order.hexdigest(),
               code_sha256=_sha(Path(__file__).read_bytes()),
               runtime_sha256=_sha(Path(__file__).with_name("neural_transfer_story_frames.py").read_bytes()),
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
    replay_updates, replay_loss_sum, replay_receipts = 0, 0., []
    for j in range(start + 1, a.steps + 1):
        idx = draw(j)
        batch = collate([texts[i] for i in idx])
        output = model(**batch)
        plan_loss, role_loss, local_target, shared = _derived_loss(output, batch["num_mask"], targets[idx], "joint")
        frame_loss, frame_counts = _frame_loss(output, batch, [frames[i] for i in idx])
        loss = plan_loss + FRAME_WEIGHT * frame_loss
        if j % REPLAY_INTERVAL == 0:
            atom_loss, receipt = replay_loss(model, replay, a.seed, j, a.arm, batch_size=REPLAY_BATCH)
            if not torch.isfinite(atom_loss):
                raise ValueError("nonfinite semantic replay loss")
            replay_updates += 1
            replay_loss_sum += float(atom_loss.detach())
            replay_receipts.append(dict(step=j, **{k: v for k, v in receipt.items() if k != "step"}))
            loss = loss + REPLAY_WEIGHT * atom_loss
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
                                frame_counts=frame_counts, replay_updates=replay_updates,
                                replay_mean_loss=replay_loss_sum/max(1,replay_updates),
                                replay_receipts=replay_receipts,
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
            replay_updates, replay_loss_sum, replay_receipts = 0, 0., []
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
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--warmup", type=Path, required=True)
    args = parser.parse_args()
    if not 8 <= args.parents <= 512 or not 1 <= args.steps <= 700:
        parser.error("bounded neural transfer story TRAIN fit")
    print(json.dumps(fit(args), indent=2, allow_nan=False))
