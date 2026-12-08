"""Matched direct depth supervision on paired two-/three-step plans."""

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

SCHEMA = "vm-neural-mixed-depth-v30"
ARMS = ("active", "detached")
DEPTH_WEIGHT = .50
POINTERS = ("initial", "operand1", "operand2", "operand3")
OPS = ("op1", "op2", "op3")
BATCH = 24


def load_model(path):
    from neural_mixed_depth_story_v30 import Model

    weights, cfg = public_model(Path(path))
    if cfg.get("schema") != SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid GSM8K two-step topology checkpoint")
    model = Model()
    model.load_state_dict(weights, strict=True)
    return model.eval(), cfg


def _loss(scores, gold, number_mask):
    """Only score heads required by each gold plan; depth never enters forward."""
    pp, oo, exact = [], [], {}
    n = len(number_mask)
    rows = torch.arange(n, device=number_mask.device)
    hits = torch.ones(n, dtype=torch.bool, device=rows.device)
    depth = gold["depth"]
    if (depth.shape != (n,) or bool(((depth != 0) & (depth != 1)).any())
            or scores["depth_logits"].shape != (n, 2)):
        raise ValueError("invalid mixed-depth labels or logits")
    for key in (*POINTERS, *OPS):
        z, y = scores[key], gold[key]
        if y.shape != (n,) or z.shape != (n, number_mask.shape[-1] if key in POINTERS else 3):
            raise ValueError("unexpected mixed-depth plan head shape")
        eligible = y >= 0
        expected = depth.bool() if key in ("operand3", "op3") else torch.ones_like(eligible)
        if not torch.equal(eligible, expected) or bool((y[eligible] >= z.shape[-1]).any()):
            raise ValueError("plan supervision does not match its required depth")
        if key in POINTERS and not bool(number_mask[rows[eligible], y[eligible]].all()):
            raise ValueError("gold pointer outside physical numeral candidates")
        value = F.cross_entropy(z, y, ignore_index=-1, reduction="none")
        (pp if key in POINTERS else oo).append(value)
        hit = z.argmax(-1) == y
        hits &= hit | ~eligible
        exact[key] = int((hit & eligible).sum())
        exact[key+"_total"] = int(eligible.sum())
    actual_depth = (depth+2).to(scores["depth_logits"].dtype)
    pointer, operation = sum(pp)/(actual_depth+1), sum(oo)/actual_depth
    decision = scores["depth_logits"].argmax(-1) == depth
    depth_loss = F.cross_entropy(scores["depth_logits"], depth)
    return ((pointer+operation).mean(), depth_loss, pointer.mean(), operation.mean(), int(hits.sum()),
            int(decision.sum()), int((hits&decision).sum()), exact)


def fit(a):
    from neural_mixed_depth_story_v30 import Model, collate, targets
    import vm_mixed_depth_story_data as corpus

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu0, wall0 = process_time(), perf_counter()
    raw = list(corpus.training_rows(a.seed, parents=a.parents))
    if (len(raw) != 2*a.parents or len({r["id"] for r in raw}) != len(raw)
            or len({r["parent"] for r in raw}) != a.parents
            or any(r["status"] != "unique" or r["depth"] not in (2,3)
                   or len(r["plan"]) != 1+2*r["depth"] for r in raw)):
        raise ValueError("unexpected original three-step TRAIN inventory")
    texts = [r["text"] for r in raw]
    plans = [r["plan"] for r in raw]
    truth = targets(plans)
    if any(truth[k].shape != (len(raw),) for k in (*POINTERS, *OPS)):
        raise ValueError("unexpected strict target count")

    groups = {}
    for i, row in enumerate(raw):
        groups.setdefault(row["parent"], []).append(i)
    if any(len(pair) != 2 or sorted(raw[j]["depth"] for j in pair) != [2,3]
           for pair in groups.values()):
        raise ValueError("expected complete depth-contrast sibling pairs")
    pairs = np.asarray(list(groups.values()), dtype=np.int64)

    def draw(step):
        rng = np.random.default_rng(np.random.SeedSequence([710612, a.seed, step]))
        chosen = rng.choice(len(pairs), size=BATCH//2, replace=False)
        return rng.permutation(pairs[chosen].flatten())

    order = sha256()
    for j in range(1, a.steps+1):
        order.update(draw(j).astype("<i8", copy=False).tobytes())
    torch.manual_seed(a.seed)
    model = Model()
    op_counts = Counter(op for p in plans for op in p[1::2])
    coverage = dict(rows=len(raw), parents=a.parents,
                    depth_counts={str(k):v for k,v in sorted(Counter(r["depth"] for r in raw).items())},
                    op_counts=dict(sorted(op_counts.items())),
                    op_sequences=dict(sorted(Counter(",".join(p[1::2]) for p in plans).items())))
    cfg = dict(schema=SCHEMA, arm=a.arm, model_arm="ordered", seed=a.seed, steps=a.steps,
               threads=a.threads, batch_size=BATCH, depth_weight=DEPTH_WEIGHT,
               recipe="12 balanced complete pairs; plan masks for nonrequired suffix", lr=.003, weight_decay=.01, coverage=coverage,
               data_sha256=_sha(_json(raw)),
               input_sha256=_sha(_json(texts)), targets_sha256=_sha(_json(plans)),
               order_sha256=order.hexdigest(), code_sha256=_sha(Path(__file__).read_bytes()),
               architecture_sha256=_sha(Path(__file__).with_name("neural_mixed_depth_story_v30.py").read_bytes()),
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
        inputs = collate([texts[i] for i in idx], arm="ordered")
        gold = {k: truth[k][idx] for k in (*POINTERS, *OPS, "depth")}
        outputs = model(**inputs)
        plan, depth, pointer, op, hit, depth_hit, joint_hit, exact = _loss(outputs, gold, inputs["num_mask"])
        loss = plan + (DEPTH_WEIGHT*depth if a.arm == "active" else 0*depth.detach())
        if not torch.isfinite(loss):
            raise ValueError("nonfinite strict plan training loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if j%100 == 0 or j == a.steps:
            ct,cw=process_time(),perf_counter()
            history.append(dict(step=j, loss=float(loss.detach()), plan_loss=float(plan.detach()),
                                depth_loss=float(depth.detach()), predicted_depth_exact=depth_hit,
                                depth_and_plan_exact=joint_hit, pointer_ce=float(pointer.detach()),
                                operator_ce=float(op.detach()), exact_plan=hit, total=len(idx),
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
    p.add_argument("--parents", type=int, default=216)
    p.add_argument("--steps", type=int, default=650)
    p.add_argument("--threads", type=int, choices=(1,2), default=1)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if not 1 <= a.steps <= 650 or not 27 <= a.parents <= 648 or a.parents % 27:
        p.error("bounded original three-step TRAIN fit")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
