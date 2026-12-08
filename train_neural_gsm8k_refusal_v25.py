"""Matched support supervision on same-digit grounded/refusal story pairs."""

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
from train_neural_transfer_story import _json, _sha

from train_neural_gsm8k_two_step_v19 import BATCH, OPS, POINTERS, _loss

SCHEMA = "vm-neural-gsm8k-refusal-v25"
ARMS = ("active", "detached")
MODEL_INPUT_ARM = "ordered"
AUX_WEIGHT = .55
def load_model(path):
    from neural_gsm8k_grounded_refusal import Model

    weights, cfg = public_model(Path(path))
    if cfg.get("schema") != SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid GSM8K two-step topology checkpoint")
    model = Model()
    model.load_state_dict(weights, strict=True)
    return model.eval(), cfg


def fit(a):
    from neural_gsm8k_grounded_refusal import Model, collate, targets
    import vm_gsm8k_refusal_contrasts as corpus

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu0, wall0 = process_time(), perf_counter()
    raw = list(corpus.training_rows(a.seed, parents=a.parents))
    if len(raw) != 2*a.parents or len({r["id"] for r in raw}) != len(raw):
        raise ValueError("unexpected grounded/refusal TRAIN row inventory")
    texts = [r["text"] for r in raw]
    plans = [r["plan"] for r in raw]
    groups = {}
    for i, r in enumerate(raw):
        if r["status"] not in ("unique", "unknown") or (r["status"] == "unique") != (r["plan"] is not None):
            raise ValueError("malformed support label or injected placeholder plan")
        groups.setdefault(r["parent"], []).append(i)
    if len(groups) != a.parents or any(
            len(p) != 2 or not [plans[j] is not None for j in p].count(True) == 1
            for p in groups.values()):
        raise ValueError("expected complete opposite-label sibling pairs")
    import re
    for p in groups.values():
        if re.findall(r"[0-9]+", texts[p[0]]) != re.findall(r"[0-9]+", texts[p[1]]):
            raise ValueError("same-parent digits changed")
    pairs = np.asarray(list(groups.values()), dtype=np.int64)
    focus = [i for i,p in enumerate(plans) if p is not None]
    truth = targets([plans[i] for i in focus])
    plan_positions = {i:j for j,i in enumerate(focus)}
    support = torch.tensor([p is not None for p in plans], dtype=torch.long)

    def draw(step):
        rng = np.random.default_rng(np.random.SeedSequence([617141, a.seed, step]))
        selected = rng.choice(len(pairs), BATCH//2, replace=False)
        return rng.permutation(pairs[selected].flatten())

    order = sha256()
    for j in range(1, a.steps+1):
        order.update(draw(j).astype("<i8", copy=False).tobytes())
    torch.manual_seed(a.seed)
    model = Model()
    op_counts = Counter(op for p in plans if p is not None for op in p[1::2])
    coverage = dict(rows=len(raw), parents=a.parents, supported=len(focus), unknown=len(raw)-len(focus),
                    op_counts=dict(sorted(op_counts.items())),
                    op_pairs=dict(sorted(Counter(",".join(p[1::2]) for p in plans if p is not None).items())))
    cfg = dict(schema=SCHEMA, arm=a.arm, model_arm=MODEL_INPUT_ARM, seed=a.seed, steps=a.steps,
               threads=a.threads, batch_size=BATCH, lr=.003, weight_decay=.01,
               coverage=coverage, support_weight=AUX_WEIGHT, recipe="12 whole TRAIN sibling pairs per batch",
               data_sha256=_sha(_json(raw)), input_sha256=_sha(_json(texts)),
               targets_sha256=_sha(_json(plans)), support_sha256=_sha(support.numpy().astype("<i8").tobytes()),
               order_sha256=order.hexdigest(), code_sha256=_sha(Path(__file__).read_bytes()),
               architecture_sha256=_sha(Path(__file__).with_name("neural_gsm8k_grounded_refusal.py").read_bytes()),
               base_architecture_sha256=_sha(Path(__file__).with_name("neural_gsm8k_operand_conditioned.py").read_bytes()),
               objective_sha256=_sha(Path(__file__).with_name("train_neural_gsm8k_two_step_v19.py").read_bytes()),
               generator_sha256=_sha(Path(corpus.__file__).read_bytes()),
               initial_sha256=_sha(b"".join(x.detach().numpy().tobytes() for x in model.state_dict().values())),
               parameters=sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True, exist_ok=True)
    checkpoint = a.out/"resume.pt"
    if a.resume:
        prior = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if prior["contract"] != cfg or not 0 < prior["step"] <= a.steps:
            raise ValueError("changed GSM8K fit contract")
        model.load_state_dict(prior["model"])
        opt.load_state_dict(prior["optimizer"])
        torch.set_rng_state(prior["rng"])
        start, history = prior["step"], prior["history"]
    else:
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        start, history = 0, []
    prior_cpu, prior_wall = (sum(h[k] for h in history) for k in ("segment_cpu", "segment_wall"))
    c, w, segment_start = cpu0, wall0, start
    for j in range(start+1, a.steps+1):
        idx = draw(j)
        inputs = collate([texts[i] for i in idx], arm=MODEL_INPUT_ARM)
        observed = support[idx]
        positive = observed.bool()
        outputs = model(**inputs)
        logits = outputs["answerable"]
        if logits.shape != (len(idx), 2) or int(positive.sum()) != BATCH//2:
            raise ValueError("expected balanced observed support batch")
        gold_idx = [plan_positions[i] for i in idx if i in plan_positions]
        gold = {k: truth[k][gold_idx] for k in (*POINTERS, *OPS)}
        selected = {k: outputs[k][positive] for k in (*POINTERS, *OPS)}
        plan, pointer, op, hit, exact = _loss(selected, gold, inputs["num_mask"][positive])
        answer_loss = F.cross_entropy(logits, observed)
        loss = plan + (AUX_WEIGHT*answer_loss if a.arm == "active" else 0*answer_loss.detach())
        if not torch.isfinite(loss):
            raise ValueError("nonfinite strict plan training loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if j%100 == 0 or j == a.steps:
            ct,cw=process_time(),perf_counter()
            predicted = logits.argmax(-1)
            correct = predicted == observed
            history.append(dict(step=j, loss=float(loss.detach()), plan_loss=float(plan.detach()),
                                support_loss=float(answer_loss.detach()), support_exact=int(correct.sum()),
                                accepted_known=int((correct & positive).sum()),
                                refused_unknown=int((correct & ~positive).sum()), pointer_ce=float(pointer.detach()),
                                operator_ce=float(op.detach()), exact_plan=hit, total=len(idx), known_plans=int(positive.sum()),
                                exact_fields=exact, segment_cpu=ct-c, segment_wall=cw-w,
                                samples=(j-segment_start)*BATCH,
                                samples_per_wall_second=(j-segment_start)*BATCH/max(cw-w,1e-9)))
            save(checkpoint, dict(step=j, model=model.state_dict(), optimizer=opt.state_dict(),
                                  rng=torch.get_rng_state(), history=history, contract=cfg))
            print(json.dumps(history[-1], allow_nan=False), flush=True)
            c,w,segment_start=ct,cw,j
    weight = a.out/"weights.npz"
    tmp = weight.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    tmp.replace(weight)
    result = dict(config=cfg, results=coverage, steps=a.steps, starting_step=start, history=history,
                  weights_sha256=_sha(weight.read_bytes()), cpu_seconds=prior_cpu+process_time()-cpu0,
                  wall_seconds=prior_wall+perf_counter()-wall0,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    tmp = a.out/"result.tmp"
    tmp.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(a.out/"result.json")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--seed", type=int, choices=(37,83), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--parents", type=int, default=256)
    p.add_argument("--steps", type=int, default=650)
    p.add_argument("--threads", type=int, choices=(1,2), default=1)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if not 1 <= a.steps <= 650 or not 12 <= a.parents <= 512:
        p.error("bounded GSM8K TRAIN fit")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
