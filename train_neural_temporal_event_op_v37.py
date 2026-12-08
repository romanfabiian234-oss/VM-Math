"""Matched direct event-operator supervision within a temporal planner."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
import re
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save
from portable_optimizer import public_model
from train_neural_transfer_story import _json, _sha

from train_neural_mixed_depth_v30 import DEPTH_WEIGHT, _loss

from train_neural_temporal_precedence_v34 import ANCHOR_WEIGHT, PRECEDENCE_WEIGHT, _precedence

SCHEMA = "vm-neural-temporal-event-op-v37"
ARMS = ("active", "detached")
EVENT_OP_WEIGHT = .35
EVENT_OPS = ("+", "-", "*")
POINTERS = ("initial", "operand1", "operand2", "operand3")
OPS = ("op1", "op2", "op3")
BATCH = 24


def load_model(path):
    from neural_temporal_event_op_v37 import Model

    weights, cfg = public_model(Path(path))
    if cfg.get("schema") != SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid GSM8K two-step topology checkpoint")
    model = Model(cfg["arm"])
    model.load_state_dict(weights, strict=True)
    return model.eval(), cfg


def fit(a):
    from neural_temporal_event_op_v37 import Model, collate, targets, anchor_targets
    import vm_temporal_event_op_data_v37 as corpus
    from neural_temporal_event_op_v37 import event_operator_targets, event_operator_loss

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu0, wall0 = process_time(), perf_counter()
    raw = list(corpus.training_rows(a.seed, parents=a.parents))
    if (len(raw) != 4*a.parents or len({r["id"] for r in raw}) != len(raw)
            or len({r["parent"] for r in raw}) != a.parents
            or any(r["status"] != "unique" or r["depth"] not in (2,3)
                   or len(r["plan"]) != 1+2*r["depth"] for r in raw)):
        raise ValueError("unexpected original three-step TRAIN inventory")
    texts = [r["text"] for r in raw]
    plans = [r["plan"] for r in raw]
    orders = [r["event_order"] for r in raw]
    receipts = [r["precedence_pairs"] for r in raw]
    if any(list(order[:len(plan[::2])]) != list(plan[::2])
           for order,plan in zip(orders,plans,strict=True)):
        raise ValueError("required plan is not the verified temporal prefix")
    truth = targets(plans)
    canonical_anchor = anchor_targets(plans)
    anchor = torch.tensor([r["anchor_index"] for r in raw], dtype=torch.long)
    if canonical_anchor.shape != anchor.shape or not torch.equal(canonical_anchor, anchor):
        raise ValueError("supplied cutoff anchor is not the final required physical operand")
    if any(truth[k].shape != (len(raw),) for k in (*POINTERS, *OPS)):
        raise ValueError("unexpected strict target count")

    groups = {}
    for i, row in enumerate(raw):
        groups.setdefault(row["parent"], []).append(i)
    ordered_values = []
    event_sequences = []
    physical_event_ops = [r["event_operators"] for r in raw]
    for text, order, event_ops, plan in zip(texts,orders,physical_event_ops,plans,strict=True):
        values = re.findall(r"[0-9]+", text)
        if len(order) != 4 or len(set(order)) != 4 or any(
                type(j) is not int or not 0 <= j < len(values) for j in order):
            raise ValueError("chronology references missing/duplicate physical numbers")
        if (not isinstance(event_ops,(list,tuple)) or len(event_ops) != len(values)
                or any((token not in EVENT_OPS) if j in order[1:] else (token is not None)
                       for j,token in enumerate(event_ops))):
            raise ValueError("verified operator labels must name exactly three physical events, no opening/foil")
        sequence = tuple(event_ops[j] for j in order[1:])
        if tuple(plan[1::2]) != sequence[:len(plan[1::2])]:
            raise ValueError("verified event operator disagrees with the supervised plan prefix")
        ordered_values.append(tuple(values[j] for j in order))
        event_sequences.append(sequence)
    checked = []
    for group in groups.values():
        slots = {(raw[i]["view"], raw[i]["depth"]): i for i in group}
        if len(group) != 4 or set(slots) != {(0,2),(0,3),(1,2),(1,3)}:
            raise ValueError("expected both layouts at each true depth")
        a0, b0, a1, b1 = (slots[k] for k in ((0,2),(0,3),(1,2),(1,3)))
        if (tuple(orders[a0]) != tuple(orders[b0]) or tuple(orders[a1]) != tuple(orders[b1])
                or tuple(orders[a0]) == tuple(orders[a1])
                or ordered_values[a0] != ordered_values[a1] or ordered_values[b0] != ordered_values[b1]
                or len({event_sequences[i] for i in (a0,b0,a1,b1)}) != 1
                or plans[a0][1::2] != plans[a1][1::2] or plans[b0][1::2] != plans[b1][1::2]
                or raw[a0]["answer"] != raw[a1]["answer"] or raw[b0]["answer"] != raw[b1]["answer"]):
            raise ValueError("matched layouts must preserve same-depth chronological operation and answer")
        checked.append((a0,b0,a1,b1))
    groups = np.asarray(checked,dtype=np.int64)

    def draw(step):
        rng = np.random.default_rng(np.random.SeedSequence([745613, a.seed, step]))
        chosen = rng.choice(len(groups), size=BATCH//4, replace=False)
        return groups[chosen].flatten()

    order = sha256()
    for j in range(1, a.steps+1):
        order.update(draw(j).astype("<i8", copy=False).tobytes())
    torch.manual_seed(a.seed)
    model = Model(a.arm)
    op_counts = Counter(op for p in plans for op in p[1::2])
    coverage = dict(rows=len(raw), parents=a.parents,
                    event_op_counts=dict(sorted(Counter(op for seq in event_sequences for op in seq).items())),
                    narrated_suffix_events_supervised=sum(r["depth"] == 2 for r in raw),
                    chronology_layout_counts={",".join(map(str,k)):v for k,v in
                                              sorted(Counter(map(tuple,orders)).items())},
                    precedence_labels={str(k):v for k,v in
                                       sorted(Counter(int(p[2]) for row in receipts for p in row).items())},
                    depth_counts={str(k):v for k,v in sorted(Counter(r["depth"] for r in raw).items())},
                    op_counts=dict(sorted(op_counts.items())),
                    op_sequences=dict(sorted(Counter(",".join(p[1::2]) for p in plans).items())))
    cfg = dict(schema=SCHEMA, arm=a.arm, model_arm="ordered", seed=a.seed, steps=a.steps,
               threads=a.threads, batch_size=BATCH, depth_weight=DEPTH_WEIGHT,
               recipe="6 complete V35 view-by-depth groups; conventional supervision both arms; JS omitted",
               event_operator_weight=EVENT_OP_WEIGHT, correction_weight=.5, physical_operator_targets_sha256=_sha(_json(physical_event_ops)),
               canonical_operator_targets_sha256=_sha(_json(event_sequences)),
               precedence_weight=PRECEDENCE_WEIGHT, chronology_targets_sha256=_sha(_json(orders)),
               pair_targets_sha256=_sha(_json(receipts)),
               canonical_events_sha256=_sha(_json(ordered_values)),
               anchor_weight=ANCHOR_WEIGHT, anchor_targets_sha256=_sha(anchor.numpy().astype("<i8").tobytes()), lr=.003, weight_decay=.01, coverage=coverage,
               data_sha256=_sha(_json(raw)),
               input_sha256=_sha(_json(texts)), targets_sha256=_sha(_json(plans)),
               order_sha256=order.hexdigest(),
               shared_loss_weights={"plan":1.,"depth":DEPTH_WEIGHT,"anchor":ANCHOR_WEIGHT,"precedence":PRECEDENCE_WEIGHT},
               sampling_reference_sha256=_sha(Path(__file__).with_name("train_neural_temporal_equivariance_v35.py").read_bytes()), code_sha256=_sha(Path(__file__).read_bytes()),
               architecture_sha256=_sha(Path(__file__).with_name("neural_temporal_event_op_v37.py").read_bytes()),
               base_architecture_sha256=_sha(Path(__file__).with_name("neural_temporal_precedence_v34.py").read_bytes()),
               precedence_loss_sha256=_sha(Path(__file__).with_name("train_neural_temporal_precedence_v34.py").read_bytes()),
               generator_sha256=_sha(Path(corpus.__file__).read_bytes()),
               plan_loss_sha256=_sha(Path(__file__).with_name("train_neural_mixed_depth_v30.py").read_bytes()),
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
        signal = outputs["anchor_logits"]
        owned_num = inputs["num_mask"]
        label = anchor[idx]
        if (signal.shape != owned_num.shape or bool((label < 0).any())
                or bool((label >= owned_num.shape[-1]).any())
                or not bool(owned_num[torch.arange(len(idx)), label].all())):
            raise ValueError("cutoff anchor outside physical observed numeric positions")
        anchor_loss = F.cross_entropy(signal, label)
        pair, pair_hit, pair_n, pair_before = _precedence(outputs["precedence_logits"], owned_num,
                                                           [orders[i] for i in idx], [receipts[i] for i in idx])
        event_logits = outputs["event_operator_logits"]
        local_orders, local_op_sequences = [orders[i] for i in idx], [event_sequences[i] for i in idx]
        direct = event_operator_targets(local_orders, local_op_sequences, owned_num)
        if (event_logits.shape != (*owned_num.shape, 3) or direct.shape != owned_num.shape
                or not bool(((direct >= 0).sum(-1) == 3).all())):
            raise ValueError("event operator heads must have exactly three verified active targets per row")
        for batch_index,row_index in enumerate(idx):
            for physical,native in enumerate(physical_event_ops[row_index]):
                expected = -1 if native is None else EVENT_OPS.index(native)
                if int(direct[batch_index,physical]) != expected:
                    raise ValueError("event operator helper differs from verified raw labels")
        event_loss = event_operator_loss(event_logits,direct)
        event_exact = int(((event_logits.argmax(-1) == direct) & (direct >= 0)).sum())
        loss = plan + DEPTH_WEIGHT*depth + ANCHOR_WEIGHT*anchor_loss + PRECEDENCE_WEIGHT*pair + (
            EVENT_OP_WEIGHT*event_loss if a.arm == "active" else 0*event_loss.detach()
        )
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
                                anchor_loss=float(anchor_loss.detach()), precedence_loss=float(pair.detach()),
                                precedence_exact=pair_hit, precedence_total=pair_n,
                                precedence_before_targets=pair_before,
                                event_operator_loss=float(event_loss.detach()), event_operator_exact=event_exact,
                                event_operator_total=int((direct>=0).sum()),
                                anchor_exact=int((signal.argmax(-1)==label).sum()),
                                depth_and_plan_exact=joint_hit, pointer_ce=float(pointer.detach()),
                                operator_ce=float(op.detach()), exact_plan=hit, total=len(idx),
                                exact_fields=exact, segment_cpu=ct-c, segment_wall=cw-w,
                                samples=(j-segment_start)*BATCH,
                                samples_per_wall_second=(j-segment_start)*BATCH/max(cw-w,1e-9)))
            save(checkpoint, dict(step=j, model=model.state_dict(), optimizer=opt.state_dict(),
                                  rng=torch.get_rng_state(), history=history, contract=cfg))
            print(json.dumps(history[-1], allow_nan=False), flush=True)
            c,w,segment_start=ct,cw,j
    if not checkpoint.is_file() or not history or history[-1]["step"] != a.steps:
        raise RuntimeError("completed training must leave the exact final checkpoint")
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
    if not 1 <= a.steps <= 650 or not 24 <= a.parents <= 648 or a.parents % 24:
        p.error("bounded original three-step TRAIN fit")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
