"""Matched operation-balanced nested GSM8K TRAIN cohorts with one grounded operator head."""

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
from train_neural_transfer_story import _json, _sha

from train_neural_gsm8k_two_step_v19 import BATCH, OPS, POINTERS, _loss

SCHEMA = "vm-neural-gsm8k-balanced-v23"
ARMS = ("narrow", "wide")
BOUNDS = {"narrow":127,"wide":511}
COUNTS = {127:109,511:153}
OPERATOR_ARM = "conditioned"
MODEL_INPUT_ARM = "ordered"
def load_model(path):
    from neural_gsm8k_operand_conditioned import Model

    weights, cfg = public_model(Path(path))
    if cfg.get("schema") != SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid GSM8K two-step topology checkpoint")
    model = Model(OPERATOR_ARM)
    model.load_state_dict(weights, strict=True)
    return model.eval(), cfg


def fit(a):
    from neural_gsm8k_operand_conditioned import Model, collate, targets
    import vm_gsm8k_two_step_plan_data as corpus

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu0, wall0 = process_time(), perf_counter()
    input_digest = _sha(a.source.read_bytes())
    if input_digest != corpus.SOURCE_SHA256:
        raise ValueError("official GSM8K TRAIN source digest mismatch")
    raw = list(corpus.training_rows(source=a.source, limit=a.bound))
    if a.bound!=BOUNDS[a.arm] or len(raw)!=COUNTS[a.bound]:
        raise ValueError("changed approved nested training cohort")
    if len({r["id"] for r in raw}) != len(raw) or any(r["status"] != "unique" for r in raw):
        raise ValueError("invalid strict corpus provenance or status")
    texts = [r["text"] for r in raw]
    plans = [r["plan"] for r in raw]
    truth = targets(plans)
    if any(truth[k].shape != (len(raw),) for k in (*POINTERS, *OPS)):
        raise ValueError("unexpected strict target count")

    import gsm8k_operation_balanced as schedule
    buckets=schedule.make_buckets(raw)
    def draw(step):
        return schedule.draw(buckets,a.seed,step,BATCH)[0]

    draw_report=schedule.audit(raw,a.seed,a.steps,BATCH)
    torch.manual_seed(a.seed)
    model = Model(OPERATOR_ARM)
    op_counts = Counter(op for p in plans for op in p[1::2])
    coverage = dict(rows=len(raw), numeric_bound=a.bound,
                    op_counts=dict(sorted(op_counts.items())),
                    op_pairs=dict(sorted(Counter(",".join(p[1::2]) for p in plans).items())))
    cfg = dict(schema=SCHEMA, arm=a.arm, model_arm=MODEL_INPUT_ARM, operator_arm=OPERATOR_ARM, seed=a.seed, steps=a.steps,
               threads=a.threads, batch_size=BATCH, lr=.003, weight_decay=.01, coverage=coverage,
               source_sha256=input_digest, data_sha256=_sha(_json(raw)),
               input_sha256=_sha(_json(texts)), targets_sha256=_sha(_json(plans)),
               order_sha256=draw_report["draw_sha256"], class_schedule_sha256=draw_report["class_schedule_sha256"],
               sampler_sha256=_sha(Path(schedule.__file__).read_bytes()), draw_report=draw_report, code_sha256=_sha(Path(__file__).read_bytes()),
               architecture_sha256=_sha(Path(__file__).with_name("neural_gsm8k_operand_conditioned.py").read_bytes()),
               base_architecture_sha256=_sha(Path(__file__).with_name("neural_gsm8k_two_step_planner.py").read_bytes()),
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
    if not 1 <= a.steps <= 650 or a.bound != BOUNDS[a.arm]:
        p.error("bounded GSM8K TRAIN fit")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
