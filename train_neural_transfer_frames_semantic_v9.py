"""Matched semantic participant warmup before identical story-frame training."""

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

SCHEMA = "vm-neural-transfer-frames-semantic-v9"
ARMS = ("aligned", "swapped")
WARMUP_PARENTS = 1536
WARMUP_STEPS = 700
WARMUP_BATCH = 32
WARMUP_LR = .002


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
    from neural_transfer_frames_semantic_warmup import prepare, warmup
    from vm_transfer_atomic_semantic_data import atomic_rows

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
               source="original synthetic semantic participants TRAIN",
               warmup_parents=WARMUP_PARENTS, warmup_steps=WARMUP_STEPS, warmup_batch_size=WARMUP_BATCH,
               warmup_lr=WARMUP_LR,
               warmup_code_sha256=_sha(Path(__file__).with_name("neural_transfer_frames_semantic_warmup.py").read_bytes()),
               atomic_data_code_sha256=_sha(Path(__file__).with_name("vm_transfer_atomic_semantic_data.py").read_bytes()),
               coverage=coverage, auxiliary_weight=AUX_WEIGHT, frame_weight=FRAME_WEIGHT,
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
    w_checkpoint = a.out / "warmup.pt"
    if not a.resume and (checkpoint.exists() or w_checkpoint.exists()):
        raise FileExistsError("refusing to overwrite an existing training checkpoint")
    if a.resume and checkpoint.exists():
        prior = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if prior["contract"] != cfg or not 0 < prior["step"] <= a.steps:
            raise ValueError("changed V9 supervised fit contract")
        model.load_state_dict(prior["model"])
        opt.load_state_dict(prior["optimizer"])
        start, history = prior["step"], prior["history"]
        torch.set_rng_state(prior["rng"])
        warm_metrics = prior["warmup_metrics"]
    else:
        if a.resume and w_checkpoint.exists():
            prior = torch.load(w_checkpoint, map_location="cpu", weights_only=True)
            if prior["contract"] != cfg or prior["phase"] != "warmup-complete":
                raise ValueError("changed V9 warmup contract")
            model.load_state_dict(prior["model"])
            torch.set_rng_state(prior["rng"])
            warm_metrics = prior["warmup_metrics"]
        else:
            cpre, wpre = process_time(), perf_counter()
            active_prefixes = ("embedding.", "char_embedding.", "number_embedding", "compose.", "encoder.",
                               "q_proj.", "q_key.", "q_equal", "src_query.", "src_key.", "src_bias.",
                               "dst_query.", "dst_key.", "dst_bias.")
            frozen = {k: v.detach().clone() for k, v in model.state_dict().items()
                      if not k.startswith(active_prefixes)}
            atomic = list(atomic_rows(a.seed, parents=WARMUP_PARENTS, split="train"))
            parents = Counter(r["parent"] for r in atomic)
            if (len(parents) != WARMUP_PARENTS or any(v != 2 for v in parents.values())
                    or len({r["id"] for r in atomic}) != len(atomic)):
                raise ValueError("unexpected atomic TRAIN sibling inventory")
            source_info = dict(rows=len(atomic), parents=len(parents),
                               raw_sha256=_sha(_json(atomic)),
                               texts_sha256=_sha(_json([r["text"] for r in atomic])),
                               by_family=dict(sorted(Counter(r["family"] for r in atomic).items())))
            prepared = prepare(atomic)
            warm_metrics = warmup(model, prepared, arm=a.arm, seed=a.seed,
                                  steps=WARMUP_STEPS, batch_size=WARMUP_BATCH, lr=WARMUP_LR)
            for k, v in model.state_dict().items():
                if not torch.isfinite(v).all() or (k in frozen and not torch.equal(v, frozen[k])):
                    raise ValueError("nonfinite tensor or unauthorized warmup update")
            warm_metrics = dict(**warm_metrics, source_cohort=source_info, phase_cpu_seconds=process_time()-cpre,
                                phase_wall_seconds=perf_counter()-wpre,
                                phase_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                                prepared_model_sha256=_sha(b"".join(
                                    v.detach().numpy().tobytes() for v in model.state_dict().values())))
            if any(not np.isfinite(v) for k, v in warm_metrics.items() if k.endswith("_loss") and isinstance(v, (float, int))):
                raise ValueError("nonfinite warmup metrics")
            save(w_checkpoint, dict(phase="warmup-complete", model=model.state_dict(),
                                    warmup_metrics=warm_metrics, rng=torch.get_rng_state(), contract=cfg))
            print(json.dumps({"warmup": warm_metrics}, allow_nan=False), flush=True)
        start, history = 0, []
    prior_cpu = sum(item["segment_cpu"] for item in history)
    prior_wall = sum(item["segment_wall"] for item in history)
    plan_c, plan_w = process_time(), perf_counter()
    c, w = plan_c, plan_w
    segment_start = start
    for j in range(start + 1, a.steps + 1):
        idx = draw(j)
        batch = collate([texts[i] for i in idx])
        output = model(**batch)
        plan_loss, role_loss, local_target, shared = _derived_loss(output, batch["num_mask"], targets[idx], "joint")
        frame_loss, frame_counts = _frame_loss(output, batch, [frames[i] for i in idx])
        loss = plan_loss + FRAME_WEIGHT * frame_loss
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
                                  rng=torch.get_rng_state(), history=history, contract=cfg, warmup_metrics=warm_metrics))
            print(json.dumps(history[-1], allow_nan=False), flush=True)
            c, w, segment_start = ct, cw, j
    weight = a.out / "weights.npz"
    tmp = weight.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, metadata=np.asarray(json.dumps(cfg, sort_keys=True)),
                            **{k: v.detach().numpy() for k, v in model.state_dict().items()})
    tmp.replace(weight)
    supervised_cpu = prior_cpu + process_time()-plan_c
    supervised_wall = prior_wall + perf_counter()-plan_w
    result = dict(config=cfg, results=coverage, steps=a.steps, starting_step=start, history=history,
                  weights_sha256=_sha(weight.read_bytes()), warmup_metrics=warm_metrics,
                  supervised_cpu_seconds=supervised_cpu, supervised_wall_seconds=supervised_wall,
                  cpu_seconds=warm_metrics["phase_cpu_seconds"]+supervised_cpu,
                  wall_seconds=warm_metrics["phase_wall_seconds"]+supervised_wall,
                  current_invocation_cpu_seconds=process_time()-cpu0,
                  current_invocation_wall_seconds=perf_counter()-wall0,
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
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 8 <= args.parents <= 512 or not 1 <= args.steps <= 800:
        parser.error("bounded neural transfer story TRAIN fit")
    print(json.dumps(fit(args), indent=2, allow_nan=False))
