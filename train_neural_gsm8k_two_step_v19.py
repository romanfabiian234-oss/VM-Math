"""Matched word-order study on strict official GSM8K TRAIN two-step labels."""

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

SCHEMA = "vm-neural-gsm8k-two-step-v19"
ARMS = {"raw": "ordered", "scrambled": "scrambled"}
POINTERS = ("initial", "operand1", "operand2")
OPS = ("op1", "op2")
BATCH = 24
MIN_TRAIN_SIZE = 96


def load_model(path):
    from neural_gsm8k_two_step_planner import Model

    weights, cfg = public_model(Path(path))
    if cfg.get("schema") != SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid GSM8K two-step topology checkpoint")
    model = Model(ARMS[cfg["arm"]])
    model.load_state_dict(weights, strict=True)
    return model.eval(), cfg


def _loss(scores, gold, number_mask):
    pp, oo = [], []
    n = len(number_mask)
    rows = torch.arange(n, device=number_mask.device)
    hits = torch.ones(n, dtype=torch.bool, device=rows.device)
    exact = {}
    for key in (*POINTERS, *OPS):
        z, y = scores[key], gold[key]
        if y.shape != (n,) or z.shape != (n, number_mask.shape[-1] if key in POINTERS else 3):
            raise ValueError("unexpected GSM8K plan head shape")
        if key in POINTERS and (torch.any(y < 0) or torch.any(y >= z.shape[-1])
                                or not number_mask[rows, y].all()):
            raise ValueError(f"gold pointer outside physical numeral candidates: {key}")
        if key in OPS and (torch.any(y < 0) or torch.any(y >= 3)):
            raise ValueError("gold operator outside fixed vocabulary")
        value = F.cross_entropy(z, y)
        (pp if key in POINTERS else oo).append(value)
        hit = z.argmax(-1) == y
        hits &= hit
        exact[key] = int(hit.sum())
    pointer, operation = torch.stack(pp).mean(), torch.stack(oo).mean()
    return pointer+operation, pointer, operation, int(hits.sum()), exact


def fit(a):
    from neural_gsm8k_two_step_planner import Model, collate, targets
    import vm_gsm8k_two_step_plan_data as corpus

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu0, wall0 = process_time(), perf_counter()
    input_digest = _sha(a.source.read_bytes())
    if input_digest != corpus.SOURCE_SHA256:
        raise ValueError("official GSM8K TRAIN source digest mismatch")
    raw = list(corpus.training_rows(source=a.source, limit=a.bound))
    if len(raw) < MIN_TRAIN_SIZE:
        raise ValueError(f"strict TRAIN support too small: {len(raw)} < {MIN_TRAIN_SIZE}")
    if len({r["id"] for r in raw}) != len(raw) or any(r["status"] != "unique" for r in raw):
        raise ValueError("invalid strict corpus provenance or status")
    texts = [r["text"] for r in raw]
    plans = [r["plan"] for r in raw]
    truth = targets(plans)
    if any(truth[k].shape != (len(raw),) for k in (*POINTERS, *OPS)):
        raise ValueError("unexpected strict target count")

    def draw(step):
        return np.random.default_rng(np.random.SeedSequence([872003, a.seed, step])).integers(
            0, len(raw), BATCH
        )

    order = sha256()
    for j in range(1, a.steps+1):
        order.update(draw(j).astype("<i8", copy=False).tobytes())
    torch.manual_seed(a.seed)
    model = Model(ARMS[a.arm])
    op_counts = Counter(op for p in plans for op in p[1::2])
    coverage = dict(rows=len(raw), numeric_bound=a.bound,
                    op_counts=dict(sorted(op_counts.items())),
                    op_pairs=dict(sorted(Counter(",".join(p[1::2]) for p in plans).items())))
    cfg = dict(schema=SCHEMA, arm=a.arm, model_arm=ARMS[a.arm], seed=a.seed, steps=a.steps,
               threads=a.threads, batch_size=BATCH, lr=.003, weight_decay=.01, coverage=coverage,
               source_sha256=input_digest, data_sha256=_sha(_json(raw)),
               input_sha256=_sha(_json(texts)), targets_sha256=_sha(_json(plans)),
               order_sha256=order.hexdigest(), code_sha256=_sha(Path(__file__).read_bytes()),
               architecture_sha256=_sha(Path(__file__).with_name("neural_gsm8k_two_step_planner.py").read_bytes()),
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
        inputs = collate([texts[i] for i in idx], arm=ARMS[a.arm])
        gold = {k: truth[k][idx] for k in (*POINTERS, *OPS)}
        outputs = model(**inputs)
        loss, pointer, op, hit, exact = _loss(outputs, gold, inputs["num_mask"])
        if not torch.isfinite(loss):
            raise ValueError("nonfinite strict plan training loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if j%100 == 0 or j == a.steps:
            ct,cw=process_time(),perf_counter()
            history.append(dict(step=j, loss=float(loss.detach()), pointer_ce=float(pointer.detach()),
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
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bound", "--limit", dest="bound", type=int, default=127)
    p.add_argument("--steps", type=int, default=650)
    p.add_argument("--threads", type=int, choices=(1,2), default=1)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if not 1 <= a.steps <= 650 or not 1 <= a.bound <= 4095:
        p.error("bounded GSM8K TRAIN fit")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
