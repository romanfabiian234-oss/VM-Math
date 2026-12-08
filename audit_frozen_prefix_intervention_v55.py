"""Retrospective representation-only prefix intervention; never an inference feature."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

from audit_feasible_depth_v39 import legal_cap
from experiment_queue import atomic
from neural_gsm8k_two_step_planner import OPS


def forward(model, batch, prefix=None, *, pointer=False, operator=False, fixed=False):
    """Force only representations passed to stage two, never the answer/value."""
    n = int(batch["num_mask"].sum())
    if (pointer or operator) and prefix is None:
        raise ValueError("intervention lacks a prefix")
    hooks = ExitStack()
    record = {"steps": 0, "feedback": 0}
    width = model.word.embedding_dim
    if fixed:
        hooks.callback(model.depth.register_forward_hook(lambda _, a, z: legal_cap(z, 3)).remove)

    def initial(_, args, result):
        candidates = args[0][..., :2 * width]
        record["selected"] = candidates[:, prefix[2], :]
        r = result.new_full(result.shape, -1e9)
        r[:, prefix[0], :] = 0
        return r

    def value(_, args):
        record["steps"] += 1
        if pointer and record["steps"] == 2:
            return (record["selected"],)
        return None

    def feedback(_, args):
        record["feedback"] += 1
        if record["feedback"] != 1 or not (pointer or operator):
            return None
        x = args[0].clone()
        if pointer:
            x[:, width:3 * width] = record["selected"]
        if operator:
            x[:, -len(OPS):] = 0
            x[:, -len(OPS) + prefix[1]] = 1
        return (x,)

    if pointer:
        if not (0 <= prefix[0] < n and 0 <= prefix[2] < n and prefix[0] != prefix[2]):
            raise ValueError("invalid physical source pair")
        hooks.callback(model.init_ptr.register_forward_hook(initial).remove)
    hooks.callback(model.prev_value.register_forward_pre_hook(value).remove)
    hooks.callback(model.action_feedback.register_forward_pre_hook(feedback).remove)
    with hooks:
        out = model(**batch, dynamic=True)
    if record["steps"] != out["runtime_steps"] or record["feedback"] != record["steps"] - 1:
        raise ValueError("prefix hook not aligned with recurrent stages")
    return out


def operation_index(label):
    return OPS.index(label) if isinstance(label, str) else int(label)


def run(a):
    import torch
    from neural_mixed_depth_story_v30 import collate, choose_at_depth
    from train_neural_goal_conditioned_roles_v52 import load_model

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    c, w = process_time(), perf_counter()
    data = a.fixture.read_bytes()
    if sha256(data).hexdigest() != a.fixture_sha:
        raise ValueError("incorrect retrospective fixture")
    rows = json.loads(data)["rows"]
    if len(rows) != 40 or len({row["id"] for row in rows}) != 40:
        raise ValueError("incorrect independent inventory")
    m, cfg = load_model(a.weights)
    if cfg["seed"] != a.seed:
        raise ValueError("incorrect seed")
    counts = {}
    with torch.inference_mode():
        for r in rows:
            batch = collate([r["text"]])
            n = int(batch["num_mask"].sum())
            for fixed in (False, True):
                original = forward(m, batch, fixed=fixed)
                decoded = choose_at_depth(original, 2, num_count=n)["plan"]
                gold = r["plan"]
                if len(gold) != 5 or len(set(gold[::2])) != 3:
                    raise ValueError("invalid gold prefix")
                prefix = (gold[0], operation_index(gold[1]), gold[2])
                prefix_exact = decoded is not None and decoded[:3] == gold[:3]
                if not prefix_exact and OPS[prefix[1]] in ("+", "*") and decoded is not None:
                    prefix_exact = decoded[1] == gold[1] and {decoded[0], decoded[2]} == {gold[0], gold[2]}
                for p, o in ((False,False),(True,False),(False,True),(True,True)):
                    out = forward(m,batch,prefix,pointer=p,operator=o,fixed=fixed) if p or o else original
                    if out["runtime_steps"] != original["runtime_steps"]:
                        raise ValueError("prefix intervention altered depth")
                    if not torch.equal(out["depth_logits"], original["depth_logits"]):
                        raise ValueError("prefix intervention altered pre-action logits")
                    # Independent, unmasked second-stage heads; no true used-index masking or whole answer.
                    loc = int(out["operand2"].argmax()) == gold[4]
                    op = int(out["op2"].argmax()) == operation_index(gold[3])
                    key = f'{"fixed2" if fixed else "dynamic"}:pointer{int(p)}:operator{int(o)}'
                    for group in ('all', 'baseline_prefix_correct' if prefix_exact else 'baseline_prefix_wrong', f'visible_{n}'):
                        counts.setdefault(key+":"+group, Counter()).update(
                            rows=1,natural_depth2=out["runtime_steps"] == 2,ptr_correct=loc,op_correct=op,joint_correct=loc and op)
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    atomic(a.out, dict(results=counts, cpu_seconds=process_time()-c, wall_seconds=perf_counter()-w,
        fixture_sha256=a.fixture_sha, weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
        scope="retrospective V52 panel, reference prefix allowed only in named interventions; never used as training, prediction or scored answer"))


if __name__ == "__main__":
    ap=ArgumentParser(description=__doc__)
    for key in ('weights','fixture','out'):
        ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--fixture-sha',required=True)
    ap.add_argument('--seed',type=int,choices=(37,83),required=True)
    ap.add_argument("--threads",type=int,choices=(1,),default=1)
    run(ap.parse_args())
