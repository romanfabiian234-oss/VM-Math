"""Matched real first-calculation auxiliary for synthetic three-step story plans."""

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

from train_neural_three_step_story_v26 import BATCH, OPS, POINTERS, _loss

SCHEMA = "vm-neural-three-step-first-calculation-v27"
ARMS = ("active", "detached")
MODEL_INPUT_ARM = "ordered"
MODEL_OPERATOR_ARM = "carry"
AUX_SIZE = 8
AUX_WEIGHT = .30
MIN_AUX_TOTAL = 64
MIN_AUX_PER_OP = 12
def load_model(path):
    from neural_three_step_story_recurrent import Model

    weights, cfg = public_model(Path(path))
    if cfg.get("schema") != SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid GSM8K two-step topology checkpoint")
    model = Model(MODEL_OPERATOR_ARM)
    model.load_state_dict(weights, strict=True)
    return model.eval(), cfg


def fit(a):
    from neural_three_step_story_recurrent import Model, collate, targets
    import vm_three_step_story_synthetic as corpus
    import vm_gsm8k_one_step_supervision as auxiliary
    from neural_gsm8k_single_step_auxiliary import targets as aux_targets, training_loss as aux_loss

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu0, wall0 = process_time(), perf_counter()
    input_digest = _sha(a.source.read_bytes())
    if input_digest != auxiliary.SOURCE_SHA256:
        raise ValueError("official GSM8K TRAIN source digest mismatch")
    raw = list(corpus.training_rows(a.seed, parents=a.parents))
    if (len(raw) != 2*a.parents or len({r["parent"] for r in raw}) != a.parents
            or any(len(r["plan"]) != 7 for r in raw)):
        raise ValueError("changed original V26 three-step cohort")
    known = {37: "f1faff8fccc8d923a062c5902808f734cb1e1f9a7fe8edc4e7bae1a5c8a82e64",
             83: "29fd92924b2cda8f5f559aad2a8824d2235f1ebb32e22aea097e80b3552a0dba"}
    if a.parents == 324 and _sha(_json(raw)) != known[a.seed]:
        raise ValueError("default original V26 TRAIN cohort is not pinned")
    if len({r["id"] for r in raw}) != len(raw) or any(r["status"] != "unique" for r in raw):
        raise ValueError("invalid strict corpus provenance or status")
    texts = [r["text"] for r in raw]
    plans = [r["plan"] for r in raw]
    truth = targets(plans)
    if any(truth[k].shape != (len(raw),) for k in (*POINTERS, *OPS)):
        raise ValueError("unexpected strict target count")

    raw_aux = list(auxiliary.first_calculation_observations(source=a.source, limit=127))
    if ({r["id"] for r in raw_aux} & {r["id"] for r in raw}
            or {r["text"] for r in raw_aux} & {r["text"] for r in raw}):
        raise ValueError("first-calculation and main TRAIN cohorts overlap")
    if len({r["id"] for r in raw_aux}) != len(raw_aux):
        raise ValueError("duplicate first-calculation IDs")
    for row in raw_aux:
        prov = row["provenance"]
        if (prov.get("task_kind") != "multistep_first_calculation_aux_only"
                or prov.get("next_annotation_replayed") is not True
                or prov.get("final_answer_used") is not False
                or "answer" in row or "status" in row):
            raise ValueError("auxiliary is not a verified first calculation from multi-step TRAIN")
    if (_sha(_json(raw_aux)) != "1d1c82a34d155e66315d4b592bed6b8a85a82fd41a757b17d1dd97f6ea08cf2e"
            or len(raw_aux) != 596):
        raise ValueError("verified auxiliary source changed or unavailable")
    aux_texts = [r["text"] for r in raw_aux]
    aux_plans = [r["plan"] for r in raw_aux]
    aux_classes = Counter(p[1] for p in aux_plans)
    if (len(raw_aux) < MIN_AUX_TOTAL or any(aux_classes[o] < MIN_AUX_PER_OP for o in ("+", "-", "*"))):
        raise ValueError(f"disjoint multi-step first-calculation scope ineligible: rows={len(raw_aux)}, operators={dict(aux_classes)}")
    aux_truth = aux_targets(aux_plans)
    by_op = {op: np.asarray([j for j,p in enumerate(aux_plans) if p[1]==op])
             for op in ("+", "-", "*")}

    def draw_aux(step):
        rng = np.random.default_rng(np.random.SeedSequence([872004, a.seed, step]))
        # Exactly 8 per step: 3+3+2, with rotating two-draw operator.
        selected = [rng.choice(by_op[op], 2 if j == step % 3 else 3, replace=False)
                    for j,op in enumerate(("+", "-", "*"))]
        return rng.permutation(np.concatenate(selected))

    def draw(step):
        return np.random.default_rng(np.random.SeedSequence([826211, a.seed, step])).integers(
            0, len(raw), BATCH
        )

    order, aux_order = sha256(), sha256()
    for j in range(1, a.steps+1):
        order.update(draw(j).astype("<i8", copy=False).tobytes())
        aux_order.update(draw_aux(j).astype("<i8", copy=False).tobytes())
    torch.manual_seed(a.seed)
    model = Model(MODEL_OPERATOR_ARM)
    op_counts = Counter(op for p in plans for op in p[1::2])
    coverage = dict(rows=len(raw), parents=a.parents, auxiliary_numeric_bound=127,
                    auxiliary_rows=len(raw_aux), auxiliary_op_counts=dict(sorted(aux_classes.items())),
                    op_counts=dict(sorted(op_counts.items())),
                    op_sequences=dict(sorted(Counter(",".join(p[1::2]) for p in plans).items())))
    cfg = dict(schema=SCHEMA, arm=a.arm, model_arm=MODEL_INPUT_ARM, operator_arm=MODEL_OPERATOR_ARM, seed=a.seed, steps=a.steps,
               threads=a.threads, batch_size=BATCH, lr=.003, weight_decay=.01, coverage=coverage,
               auxiliary_scope="observed_first_calculation on disjoint multi-step TRAIN, never complete answer", auxiliary_weight=AUX_WEIGHT,
               auxiliary_batch_size=AUX_SIZE, auxiliary_order_sha256=aux_order.hexdigest(),
               auxiliary_data_sha256=_sha(_json(raw_aux)), auxiliary_target_sha256=_sha(_json(aux_plans)),
               auxiliary_generator_sha256=_sha(Path(auxiliary.__file__).read_bytes()),
               auxiliary_helper_sha256=_sha(Path(__file__).with_name("neural_gsm8k_single_step_auxiliary.py").read_bytes()),
               source_sha256=input_digest, data_sha256=_sha(_json(raw)),
               input_sha256=_sha(_json(texts)), targets_sha256=_sha(_json(plans)),
               order_sha256=order.hexdigest(), code_sha256=_sha(Path(__file__).read_bytes()),
               architecture_sha256=_sha(Path(__file__).with_name("neural_three_step_story_recurrent.py").read_bytes()),
               base_architecture_sha256=_sha(Path(__file__).with_name("neural_gsm8k_two_step_planner.py").read_bytes()),
               objective_sha256=_sha(Path(__file__).with_name("train_neural_three_step_story_v26.py").read_bytes()),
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
        aux_idx = draw_aux(j)
        inputs = collate([texts[i] for i in idx] + [aux_texts[i] for i in aux_idx],
                         arm=MODEL_INPUT_ARM)
        gold = {k: truth[k][idx] for k in (*POINTERS, *OPS)}
        extra_gold = {k: y[aux_idx] for k,y in aux_truth.items()}
        full = model(**inputs)
        outputs = {k: v[:BATCH] for k,v in full.items()}
        extras = {k: v[BATCH:] for k,v in full.items()}
        base, pointer, op, hit, exact = _loss(outputs, gold, inputs["num_mask"][:BATCH])
        aux = aux_loss(extras, extra_gold, num_mask=inputs["num_mask"][BATCH:])
        loss = base + (AUX_WEIGHT*aux if a.arm == "active" else 0*aux.detach())
        if not torch.isfinite(loss):
            raise ValueError("nonfinite strict plan training loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if j%100 == 0 or j == a.steps:
            ct,cw=process_time(),perf_counter()
            extra_hit = {key:int((extras[key].argmax(-1)==extra_gold[key]).sum()) for key in extra_gold}
            history.append(dict(step=j, loss=float(loss.detach()), main_loss=float(base.detach()),
                                auxiliary_loss=float(aux.detach()), auxiliary_exact_fields=extra_hit, pointer_ce=float(pointer.detach()),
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
    p.add_argument("--parents", type=int, default=324)
    p.add_argument("--steps", type=int, default=650)
    p.add_argument("--threads", type=int, choices=(1,2), default=1)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if not 1 <= a.steps <= 650 or not 27 <= a.parents <= 648 or a.parents % 27:
        p.error("bounded GSM8K TRAIN fit")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
