"""Matched explained vs detached actor/issue supervision for scope decisions."""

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

from train_neural_transfer_story_frames import _marginal

SCHEMA = "vm-neural-transfer-scope-explained-v1"
ARMS = ("explained", "free")
MODES = ("supported", "missing_opening", "missing_amount", "missing_direction", "conflicting_count")
AUX_WEIGHT = .35


def load_model(path):
    from neural_transfer_scope_explained import Model

    weights, cfg = public_model(Path(path))
    if cfg.get("schema") != SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid neural transfer story checkpoint")
    model = Model(cfg["arm"])
    model.load_state_dict(weights, strict=True)
    return model.eval(), cfg


def _target(row):
    status = row["status"]
    issue = row["explanation"]["issue_index"]
    if status not in ("unique", "unknown") or type(issue) is not int or not 0 <= issue < 4:
        raise ValueError("invalid scope/issue target label")
    return 0 if status == "unique" else 1 + issue


def _explanations(output, rows):
    story = output["story_mask"]
    if story.ndim != 2 or story.dtype != torch.bool or len(story) != len(rows):
        raise ValueError("expected physical narrative token mask")
    arg = {k: torch.zeros_like(story) for k in ("question", "affected")}
    issue = torch.empty(len(rows), dtype=torch.long, device=story.device)
    for j, obj in enumerate(rows):
        info = obj["explanation"]
        for k, masks in arg.items():
            positions = info[k]
            if (not isinstance(positions, (tuple, list))
                    or any(type(p) is not int or not 0 <= p < story.shape[-1]
                           or not bool(story[j, p]) for p in positions)
                    or len(set(positions)) != len(positions)):
                raise ValueError("scope explanation offsets outside eligible raw story tokens")
            masks[j, list(positions)] = True
        issue[j] = info["issue_index"]
    query, q_hit, q_n = _marginal(output["query_logits"], arg["question"], story)
    affected, a_hit, a_n = _marginal(output["affected_logits"], arg["affected"], story)
    i_log = output["issue_logits"]
    if i_log.shape != (len(rows), 4) or not torch.isfinite(i_log).all():
        raise ValueError("invalid raw issue logits")
    classifier = F.cross_entropy(i_log, issue)
    return (query + affected + classifier)/3, {
        "query_exact": q_hit, "query_total": q_n,
        "affected_exact": a_hit, "affected_total": a_n,
        "issue_exact": int((i_log.argmax(-1) == issue).sum()), "issue_total": len(issue),
    }


def _mode(output, size):
    z = output["mode_logits"]
    if z.shape != (size, len(MODES)) or not torch.isfinite(z).all():
        raise ValueError("mode logits not finite or not [B,5]")
    return z


@torch.inference_mode()
def score_text(model, text):
    """Raw mode and binding predictions; no fixed or tuned confidence gate."""
    from neural_transfer_scope_explained import collate

    output = model(**collate([text]))
    logits = _mode(output, 1)[0]
    return dict(scores=logits.tolist(), mode=MODES[int(logits.argmax())],
                support_margin=float(logits[0]-logits[1:].logsumexp(0)),
                support_probability=float(logits.softmax(-1)[0]),
                binding_probability=float(output["binding_probability"][0]))


def fit(a):
    from neural_transfer_scope_explained import Model, collate
    import vm_transfer_scope_explained_data as corpus

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu0, wall0 = process_time(), perf_counter()
    raw = list(corpus.training_rows(a.seed, parents=a.parents))
    if len({r["id"] for r in raw}) != len(raw) or len({r["parent"] for r in raw}) != a.parents:
        raise ValueError("unexpected TRAIN parent/ID inventory")
    texts = [_public(r) for r in raw]
    targets = torch.tensor([_target(r) for r in raw], dtype=torch.long)
    classes = Counter((targets == 0).to(torch.int64).tolist())
    if classes[0] != classes[1] or set(classes) != {0, 1}:
        raise ValueError("expected both supported and true refusal TRAIN labels")

    grouped = {}
    for index, row in enumerate(raw):
        grouped.setdefault(row["parent"], []).append(index)
    pairs = []
    for indices in grouped.values():
        if len(indices) != 2 or int((targets[indices] == 0).sum()) != 1:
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
    coverage = dict(rows=len(raw), parents=a.parents, supported=classes[1], refusal=classes[0],
                    mode_counts={k: int((targets == j).sum()) for j, k in enumerate(MODES)})
    cfg = dict(schema=SCHEMA, arm=a.arm, seed=a.seed, parents=a.parents, steps=a.steps,
               threads=a.threads, lr=.003, weight_decay=.01, batch_size=BATCH_SIZE,
               recipe="balanced complete sibling minibatches",
               coverage=coverage, modes=list(MODES), auxiliary_weight=AUX_WEIGHT,
               explanation_loss_sha256=_sha(Path(__file__).with_name("train_neural_transfer_story_frames.py").read_bytes()),
               explanation_targets_sha256=_sha(_json([r["explanation"] for r in raw])), data_sha256=_sha(_json(raw)), input_sha256=_sha(_json(texts)),
               targets_sha256=_sha(targets.numpy().astype("<i8").tobytes()), order_sha256=order.hexdigest(),
               code_sha256=_sha(Path(__file__).read_bytes()),
               runtime_sha256=_sha(Path(__file__).with_name("neural_transfer_scope_explained.py").read_bytes()),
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
        logits = _mode(output, len(idx))
        y = targets[idx]
        mode_loss = F.cross_entropy(logits, y)
        explanation_loss, explanation_counts = _explanations(output, [raw[i] for i in idx])
        loss = mode_loss + (AUX_WEIGHT * explanation_loss if a.arm == "explained"
                            else 0 * explanation_loss.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if j % 100 == 0 or j == a.steps:
            ct, cw = process_time(), perf_counter()
            predicted = logits.argmax(-1)
            supported = y == 0
            hit = (predicted == 0) == supported
            history.append(dict(step=j, loss=float(loss.detach()), mode_loss=float(mode_loss.detach()),
                                explanation_loss=float(explanation_loss.detach()),
                                explanation_counts=explanation_counts,
                                mode_exact=int((predicted == y).sum()), eligibility_exact=int(hit.sum()),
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
    if not 8 <= args.parents <= 512 or not 1 <= args.steps <= 1000:
        parser.error("bounded neural transfer story TRAIN fit")
    print(json.dumps(fit(args), indent=2, allow_nan=False))
