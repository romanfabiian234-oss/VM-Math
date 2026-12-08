"""Matched literal/indirect goal phrasing with identical verified training labels."""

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

from train_neural_authentic_pair_rank_v43 import INTERMEDIATE, _verify_snapshots
from train_neural_authentic_pair_op_v41 import _portable, _real_pair_loss

SCHEMA = "vm-neural-goal-coreference-v54"
GOAL_PLAN_WEIGHT = .25
GOAL_CONTRAST_WEIGHT = .25
GOAL_BATCH = 8
CONTINUATION_WEIGHT = .30
CONTINUATION_BATCH = 8
MODEL_ARM = "linked"
PAIR_WEIGHT = .30
PAIR_BATCH = 8
SNAPSHOT_INTERVAL = 100
ARMS = ("active", "detached")
EVENT_OP_WEIGHT = .35
EVENT_OPS = ("+", "-", "*")
POINTERS = ("initial", "operand1", "operand2", "operand3")
OPS = ("op1", "op2", "op3")
BATCH = 24


def load_model(path):
    from neural_authentic_action_feedback_v45 import Model

    weights, cfg = public_model(Path(path))
    if cfg.get("schema") != SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid GSM8K two-step topology checkpoint")
    model = Model(MODEL_ARM)
    model.load_state_dict(weights, strict=True)
    return model.eval(), cfg


def fit(a):
    from neural_authentic_action_feedback_v45 import Model, collate, targets, anchor_targets
    import vm_temporal_event_op_data_v37 as corpus
    from neural_temporal_event_op_v37 import event_operator_targets, event_operator_loss
    import vm_authentic_pair_op_data_v41 as authentic
    import vm_authentic_continuation_op_data_v46 as continuation
    from neural_authentic_continuation_aux_v46 import continuation_loss
    from neural_authentic_foil_aux_v47 import foil_loss
    import vm_goal_coreference_data_v54 as goal_data
    import vm_same_body_goal_pair_data_v51 as original_goal_data
    from neural_same_body_goal_contrast_v51 import goal_contrast_loss, commuted_first_variants

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu0, wall0 = process_time(), perf_counter()
    real_source_sha = _sha(a.source.read_bytes())
    real = list(authentic.training_rows(source=a.source,limit=127))
    real_groups = {op: np.asarray([j for j,q in enumerate(real) if q["operator"]==op])
                   for op in EVENT_OPS}
    if (len(real) != 596 or _sha(_json(real)) != "96e9e0c5b14add39017569e9d2f97879c5a2324572162900466c5293e193108f"
            or len({q["id"] for q in real}) != len(real)
            or any(len(x) < 12 for x in real_groups.values())
            or any("answer" in q or "status" in q for q in real)):
        raise ValueError("authentic TRAIN first-calculation cohort unavailable or unverified")
    raw = list(corpus.training_rows(a.seed, parents=a.parents))
    if {q["id"] for q in raw}&{q["id"] for q in real} or {q["text"] for q in raw}&{q["text"] for q in real}:
        raise ValueError("synthetic and authentic TRAIN cohorts overlap")
    if (len(raw) != 4*a.parents or len({r["id"] for r in raw}) != len(raw)
            or len({r["parent"] for r in raw}) != a.parents
            or any(r["status"] != "unique" or r["depth"] not in (2,3)
                   or len(r["plan"]) != 1+2*r["depth"] for r in raw)):
        raise ValueError("unexpected original three-step TRAIN inventory")
    later = list(continuation.training_rows(source=a.source))
    left_ids = {q["id"] for q in raw+real}
    left_text = {q["text"] for q in raw+real}
    if (len(later) != 109 or len({q["id"] for q in later}) != len(later)
            or left_ids & {q["id"] for q in later}
            or left_text & {q["text"] for q in later}):
        raise ValueError("continuation TRAIN cohort missing or not disjoint")
    for q in later:
        p = q["plan"]
        if (len(p) != 5 or list(q["first_pair"]) != [p[0],p[2]]
                or q["first_op"] != p[1] or q["second_pointer"] != p[4] or q["second_op"] != p[3]
                or q["second_op"] not in EVENT_OPS or type(q["verified_intermediate"]) is not int
                or q["intermediate_use_count"] != 1):
            raise ValueError("continuation labels not verified against strict physical plan")
    later_groups = {op: np.asarray([i for i,q in enumerate(later) if q["second_op"]==op])
                    for op in EVENT_OPS}
    if any(len(ix) < 12 for ix in later_groups.values()):
        raise ValueError("insufficient verified continuation op coverage")
    all_goal_rows = list(goal_data.training_rows(a.seed,parents=a.parents))
    original_goals = {r["id"]:r for r in original_goal_data.training_rows(a.seed,parents=a.parents)}
    groups_by_view = {}
    for r in all_goal_rows:
        key = (r["view"],r["goal"])
        g = groups_by_view.setdefault(r["parent"],{})
        if key in g:
            raise ValueError("duplicate goal rendering view")
        g[key] = r
    if len(all_goal_rows)!=4*a.parents or len(groups_by_view)!=a.parents:
        raise ValueError("incomplete two-goal-by-two-view corpus")
    cross_view = []
    checked_source_id = set()
    chosen_view = 1 if a.arm=="active" else 0
    goal_rows = []
    for rendered in groups_by_view.values():
        if set(rendered)!={(0,0),(0,1),(1,0),(1,1)}:
            raise ValueError("requires both views of both original goals")
        for k in (0,1):
            literal, indirect = rendered[0,k], rendered[1,k]
            base_id = literal["provenance"]["v51_source_id"]
            original = original_goals.get(base_id)
            if (base_id in checked_source_id or original is None
                    or indirect["provenance"]["v51_source_id"]!=base_id
                    or literal["question_view"]!="literal" or indirect["question_view"]!="indirect"
                    or literal["text"]!=original["text"] or literal["question"]!=original["question"]
                    or literal["question"]==indirect["question"] or literal["text"]==indirect["text"]
                    or literal["reference_basis"]!=indirect["reference_basis"]
                    or literal["referent_order"]!=indirect["referent_order"]
                    or literal["provenance"]["checked_referent"]!=indirect["provenance"]["checked_referent"]
                    or literal["provenance"]["synthetic_query_only"] is not False
                    or indirect["provenance"]["synthetic_query_only"] is not True
                    or any(literal[key]!=indirect[key] or literal[key]!=original[key]
                           for key in ("body","plan","answer","depth","status"))):
                raise ValueError("query-only rendering must preserve exact V51 body/goal labels")
            digits=re.findall(r"[0-9]+",literal["text"])
            if digits!=re.findall(r"[0-9]+",indirect["text"]):
                raise ValueError("indirect query changed the physical numeral inventory")
            checked_source_id.add(base_id)
            cross_view.append((base_id, literal["parent"],k, literal["body"],digits,
                               literal["plan"],literal["answer"],literal["reference_basis"],
                               literal["referent_order"]))
            goal_rows.append(rendered[chosen_view,k])
    if checked_source_id!=set(original_goals):
        raise ValueError("rendered goals must cover exactly the original cohort")
    if (len(goal_rows) != 2*a.parents or len({r["id"] for r in goal_rows}) != len(goal_rows)
            or {r["id"] for r in goal_rows} & {r["id"] for r in raw+real+later}
            or {r["text"] for r in goal_rows} & {r["text"] for r in raw+real+later}):
        raise ValueError("same-body original goal cohort missing or overlaps another TRAIN lane")
    grouped_goals = {}
    for i,row in enumerate(goal_rows):
        grouped_goals.setdefault(row["parent"], []).append(i)
    if len(grouped_goals)!=a.parents or any(len(v)!=2 for v in grouped_goals.values()):
        raise ValueError("expected complete alternative supported goal siblings")
    paired_goals = list(grouped_goals.values())
    canonical = []
    same_ordered_first = 0
    from operator import add, sub, mul
    math_ops = {"+":add,"-":sub,"*":mul}
    for i,j in paired_goals:
        a0,b0=goal_rows[i],goal_rows[j]
        digits = re.findall(r"[0-9]+",a0["body"])
        if (a0["body"] != b0["body"] or a0["text"] == b0["text"]
                or a0["answer"] == b0["answer"] or len(digits) not in (4,5)
                or any(r["status"]!="unique" or r["depth"]!=2 or not r["text"].startswith(r["body"])
                       or r["text"][len(r["body"]):].strip()!=r["question"].strip()
                       or re.findall(r"[0-9]+",r["text"])!=digits for r in (a0,b0))
                or set(commuted_first_variants(a0["plan"]))==set(commuted_first_variants(b0["plan"]))):
            raise ValueError("same-body pair is unsupported, not fixed depth2, or not genuinely contrasting")
        for r in (a0,b0):
            m,op,n,op2,k = r["plan"]
            if any(x>=len(digits) for x in (m,n,k)) or type(r["answer"]) is not int:
                raise ValueError("goal pointer not backed by a visible source numeral")
            outcome = math_ops[op2](math_ops[op](int(digits[m]),int(digits[n])),int(digits[k]))
            if outcome != r["answer"]:
                raise ValueError("goal target failed an offline replay")
        canonical.append((a0["parent"],digits,a0["plan"],b0["plan"]))
        same_ordered_first += int(a0["plan"][:3] == b0["plan"][:3])
    paired_goals=np.asarray(paired_goals,dtype=np.int64)
    goal_pairs = [(j,j+1) for j in range(0,GOAL_BATCH,2)]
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

    def real_draw(step):
        rng = np.random.default_rng(np.random.SeedSequence([414109,a.seed,step]))
        groups = [rng.choice(real_groups[op],2 if k == step % 3 else 3,replace=False)
                  for k,op in enumerate(EVENT_OPS)]
        return rng.permutation(np.concatenate(groups))

    def later_draw(step):
        rng = np.random.default_rng(np.random.SeedSequence([460221,a.seed,step]))
        pieces = [rng.choice(later_groups[op],2 if k == step % 3 else 3,replace=False)
                  for k,op in enumerate(EVENT_OPS)]
        return rng.permutation(np.concatenate(pieces))

    def goal_draw(step):
        rng = np.random.default_rng(np.random.SeedSequence([510611,a.seed,step]))
        selected = rng.choice(len(paired_goals),GOAL_BATCH//2,replace=False)
        return paired_goals[selected].flatten()

    order, extra_order, later_order, goal_order = sha256(), sha256(), sha256(), sha256()
    for j in range(1, a.steps+1):
        order.update(draw(j).astype("<i8", copy=False).tobytes())
        extra_order.update(real_draw(j).astype("<i8",copy=False).tobytes())
        later_order.update(later_draw(j).astype("<i8",copy=False).tobytes())
        goal_order.update(goal_draw(j).astype("<i8",copy=False).tobytes())
    torch.manual_seed(a.seed)
    model = Model(MODEL_ARM)
    op_counts = Counter(op for p in plans for op in p[1::2])
    coverage = dict(rows=len(raw), parents=a.parents, real_rows=len(real),
                    goal_all_view_rows=len(all_goal_rows),
                    goal_rows=len(goal_rows), goal_parents=len(paired_goals),
                    goal_pairs_same_ordered_first=same_ordered_first,
                    continuation_rows=len(later), continuation_ops={op:len(ix) for op,ix in later_groups.items()},
                    real_operator_counts={op:len(ix) for op,ix in real_groups.items()},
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
               recipe="V51 objective incl contrast active both. Only rendered query differs, 4 complete goal pairs",
               selected_goal_view="indirect" if a.arm=="active" else "literal",
               all_goal_views_sha256=_sha(_json(all_goal_rows)),
               selected_query_sha256=_sha(_json([r["question"] for r in goal_rows])),
               source_canonical_mapping_sha256=_sha(_json(cross_view)),
               source_body_sha256=_sha(_json([r["body"] for r in goal_rows])),
               v51_source_trainer_sha256=_sha(Path(__file__).with_name("train_neural_same_body_goal_contrast_v51.py").read_bytes()),
               goal_plan_weight=GOAL_PLAN_WEIGHT, goal_contrast_weight=GOAL_CONTRAST_WEIGHT, goal_batch=GOAL_BATCH,
               goal_scope="fully original synthetic confirmed supported goals, no copied authentic text",
               goal_data_sha256=_sha(_json(goal_rows)), goal_canonical_sha256=_sha(_json(canonical)),
               goal_order_sha256=goal_order.hexdigest(),
               goal_adapter_sha256=_sha(Path(goal_data.__file__).read_bytes()),
               goal_loss_sha256=_sha(Path(__file__).with_name("neural_same_body_goal_contrast_v51.py").read_bytes()),
               goal_plan_loss_sha256=_sha(Path(__file__).with_name("neural_authentic_foil_aux_v47.py").read_bytes()),
               event_operator_weight=EVENT_OP_WEIGHT, correction_weight=.5, pair_weight=PAIR_WEIGHT, pair_batch=PAIR_BATCH,
               real_source_sha256=real_source_sha, real_data_sha256=_sha(_json(real)),
               real_order_sha256=extra_order.hexdigest(), snapshots_every=SNAPSHOT_INTERVAL,
               intermediate_step=INTERMEDIATE, model_feedback_arm=MODEL_ARM, continuation_weight=CONTINUATION_WEIGHT,
               continuation_batch=CONTINUATION_BATCH, continuation_order_sha256=later_order.hexdigest(),
               continuation_data_sha256=_sha(_json(later)),
               continuation_targets_sha256=_sha(_json([(q["second_pointer"],q["second_op"]) for q in later])),
               continuation_generator_sha256=_sha(Path(continuation.__file__).read_bytes()),
               continuation_loss_sha256=_sha(Path(__file__).with_name("neural_authentic_continuation_aux_v46.py").read_bytes()),
               continuation_scope="verified second-step physical pointer + op only, no teacher forcing",
               feedback_weight=.5, feedback_scope="predicted op posterior vs uniform; no teacher forcing",
               snapshot_contract_sha256=_sha(Path(__file__).with_name("train_neural_authentic_pair_rank_v43.py").read_bytes()),
               ordered_pair_loss_sha256=_sha(Path(__file__).with_name("train_neural_authentic_pair_op_v41.py").read_bytes()),
               real_targets_sha256=_sha(_json([(r["operator"],r["pair_targets"]) for r in real])),
               real_generator_sha256=_sha(Path(authentic.__file__).read_bytes()),
               real_scope="official TRAIN first calculation; no final answer or overlap with synthetic or V19 main109",
               pair_context="all visible numeral pairs over full raw question; cross-sentence pairs allowed", physical_operator_targets_sha256=_sha(_json(physical_event_ops)),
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
               architecture_sha256=_sha(Path(__file__).with_name("neural_authentic_action_feedback_v45.py").read_bytes()),
               pair_base_architecture_sha256=_sha(Path(__file__).with_name("neural_authentic_pair_op_v41.py").read_bytes()),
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
        _verify_snapshots(a.out, history, start, terminal=(start == a.steps))
    else:
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        start, history = 0, []
    prior_cpu, prior_wall = (sum(h[k] for h in history) for k in ("segment_cpu", "segment_wall"))
    c, w, segment_start = cpu0, wall0, start
    for j in range(start+1, a.steps+1):
        idx, actual_idx, continuation_idx = draw(j), real_draw(j), later_draw(j)
        actual = [real[i] for i in actual_idx]
        current_later = [later[i] for i in continuation_idx]
        current_goals = [goal_rows[i] for i in goal_draw(j)]
        split = BATCH+PAIR_BATCH
        goal_start = split+CONTINUATION_BATCH
        inputs = collate([texts[i] for i in idx] + [r["text"] for r in actual+current_later+current_goals], arm="ordered")
        gold = {k: truth[k][idx] for k in (*POINTERS, *OPS, "depth")}
        all_outputs = model(**inputs)
        outputs = {k:v[:BATCH] for k,v in all_outputs.items()}
        plan, depth, pointer, op, hit, depth_hit, joint_hit, exact = _loss(outputs, gold, inputs["num_mask"][:BATCH])
        signal = outputs["anchor_logits"]
        owned_num = inputs["num_mask"][:BATCH]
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
        real_loss, real_hit, real_total = _real_pair_loss(
            all_outputs["pair_operator_logits"][BATCH:split], inputs["num_mask"][BATCH:split], actual)
        later_out = {k:v[split:goal_start] for k,v in all_outputs.items()}
        later_loss, later_receipt = continuation_loss(later_out, [r["plan"] for r in current_later],
                                                       num_mask=inputs["num_mask"][split:goal_start])
        gm = inputs["num_mask"][goal_start:]
        go = {k:v[goal_start:] for k,v in all_outputs.items()}
        gp = [r["plan"] for r in current_goals]
        gp_ce, gp_receipt = foil_loss(go,gp,num_mask=gm,allowed_counts=(4,5),op_weight=1.)
        if gp_receipt["supervised_rows"] != GOAL_BATCH:
            raise ValueError("goal rows unexpectedly dropped from conventional supervision")
        gl, gl_receipt = goal_contrast_loss(go,gp,gm,pairs=goal_pairs)
        loss = (plan + DEPTH_WEIGHT*depth + ANCHOR_WEIGHT*anchor_loss + PRECEDENCE_WEIGHT*pair
                + EVENT_OP_WEIGHT*event_loss + PAIR_WEIGHT*real_loss + CONTINUATION_WEIGHT*later_loss
                + GOAL_PLAN_WEIGHT*gp_ce + GOAL_CONTRAST_WEIGHT*gl)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite strict plan training loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if j%SNAPSHOT_INTERVAL == 0 or j == a.steps:
            ct,cw=process_time(),perf_counter()
            snapshot, snapshot_sha = None, None
            if j == INTERMEDIATE or j == a.steps:
                snapshot = a.out/f"weights-step-{j:04d}.npz"
                snapshot_sha = _portable(snapshot,model,cfg)
            fb = outputs.get("feedback_energy")
            feedback_mean = (None if fb is None or not fb.numel() else float(fb.detach().mean()))
            history.append(dict(step=j, loss=float(loss.detach()), plan_loss=float(plan.detach()),
                                depth_loss=float(depth.detach()), predicted_depth_exact=depth_hit,
                                anchor_loss=float(anchor_loss.detach()), precedence_loss=float(pair.detach()),
                                precedence_exact=pair_hit, precedence_total=pair_n,
                                precedence_before_targets=pair_before,
                                event_operator_loss=float(event_loss.detach()), event_operator_exact=event_exact,
                                event_operator_total=int((direct>=0).sum()), real_pair_loss=float(real_loss.detach()),
                                real_pair_exact=real_hit, real_pair_total=real_total,
                                continuation_loss=float(later_loss.detach()), continuation_receipt=later_receipt,
                                goal_plan_loss=float(gp_ce.detach()), goal_plan_receipt=gp_receipt,
                                goal_contrast_loss=float(gl.detach()), goal_contrast_receipt=gl_receipt,
                                snapshot=None if snapshot is None else snapshot.name, snapshot_sha256=snapshot_sha,
                                feedback_residual_mean=feedback_mean,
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
    _verify_snapshots(a.out, history, a.steps, terminal=True)
    weight = a.out/"weights.npz"
    try:
        weight.hardlink_to(a.out/history[-1]["snapshot"])
    except FileExistsError:
        if _sha(weight.read_bytes()) != history[-1]["snapshot_sha256"]:
            raise RuntimeError("existing final weights disagree with verified snapshot")
    if _sha(weight.read_bytes()) != history[-1]["snapshot_sha256"]:
        raise RuntimeError("final weights disagree with verified snapshot")
    result = dict(config=cfg, results=coverage, steps=a.steps, starting_step=start, history=history,
                  weights_sha256=_sha(weight.read_bytes()), native_sha256=_sha(checkpoint.read_bytes()), cpu_seconds=prior_cpu+process_time()-cpu0,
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
    p.add_argument("--parents", type=int, default=216)
    p.add_argument("--steps", type=int, default=650)
    p.add_argument("--threads", type=int, choices=(1,2), default=1)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if not 1 <= a.steps <= 650 or not 24 <= a.parents <= 648 or a.parents % 24:
        p.error("bounded original three-step TRAIN fit")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
