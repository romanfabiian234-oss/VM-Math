"""Evaluate blind scalar answers; bounded factor search is an offline diagnostic."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from heapq import nsmallest
from math import isfinite
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter, process_time

from audit_hidden_rule_induction_reference import v1_reference
from audit_neural_hidden_rule import public, split_fields


KS = (1, 4, 16, 32)
FACTORS = (("guard_scores", 54), ("left_scores", 8), ("right_scores", 8))
STATUSES = {"determined": "unique", "ambiguous": "ambiguous", "contradiction": "contradictory"}


def checked_logits(value, n):
    if (not isinstance(value, (tuple, list)) or len(value) != n or
            any(type(x) not in (int, float) or not isfinite(x) for x in value)):
        raise ValueError("invalid frozen logit inventory")
    return value


def rank_programs(prediction, k=max(KS)):
    """Fixed additive factorial ranking over 3024 IDs; execute none here."""
    if type(k) is not int or not 1 <= k <= max(KS):
        raise ValueError("offline top-K exceeds declared cap")
    g, a, b = (checked_logits(prediction[x], n) for x, n in FACTORS)
    return nsmallest(k, ((i, j, l) for i in range(len(g)) for j in range(len(a))
                         for l in range(len(b)) if j != l),
                     key=lambda p: (-g[p[0]] - a[p[1]] - b[p[2]], p))


def offline_prefixes(row, prediction, execute):
    """Evaluate each proposed factor program once, then inspect shared prefixes.

    No target, source rule, or exhaustive verifier is accepted by this API.
    An empty/discordant prefix offers no answer; unanimity is not a proof.
    """
    options = rank_programs(prediction)
    reports = {}
    supported = []
    blows = answered = 0
    for rank, program in enumerate(options, 1):
        for x, y in row["demos"]:
            blows += 1
            if execute(program, x) != y:
                break
        else:
            value = execute(program, row["query"])
            if type(value) is not int or not -7 <= value <= 7:
                raise ValueError("factor program output outside declared range")
            answered += 1
            supported.append((program, value))
        if rank in KS:
            seen = tuple(sorted({a for _, a in supported}))
            reports[rank] = dict(checked=rank, supported=len(supported),
                                 demo_evaluations=blows, query_evaluations=answered,
                                 first_supported=supported[0][1] if supported else None,
                                 supported_outputs=list(seen),
                                 consensus=seen[0] if len(seen) == 1 else None)
    return reports


def counter_add(counter, value, expected, state):
    counter.update(rows=1, exact=int(value == expected),
                   exact_positive=int(value == expected and expected is not None),
                   accepted=int(value is not None), refused=int(value is None),
                   false_accept=int(expected is None and value is not None),
                   contradict_accepted=int(state == "contradictory" and value is not None),
                   ambiguous_accepted=int(state == "ambiguous" and value is not None),
                   wrong_value=int(expected is not None and value is not None and value != expected))


def report_pairs(by_parent):
    return {key: dict(rows=len(values), pair=len(values)==2 and all(t[0] for t in values),
                      supported_pair=len(values)==2 and all(t[1] for t in values))
            for key, values in by_parent.items()}


def assess(raw, scorer=None, *, execute=None, permute_demos=False, reference=None):
    """Pipeline boundary: scorer receives only public observations and query."""
    ref = reference if reference is not None else v1_reference()
    by_status = defaultdict(Counter)
    by_parent = defaultdict(list)
    alt_parent = {k: {v: defaultdict(list) for v in ("consensus","first_supported")} for k in KS}
    offline_totals = {k: {v: defaultdict(Counter) for v in ("consensus","first_supported")} for k in KS}
    budget = {k: Counter() for k in KS}
    rows = []
    robust = Counter()
    ids = set()
    for row in raw:
        if (not isinstance(row.get("id"), str) or row["id"] in ids or
                not isinstance(row.get("parent"), str)):
            raise ValueError("invalid/duplicate episode identity")
        ids.add(row["id"])
        q = public(row)
        if any(x == q["query"] for x, _ in q["demos"]):
            raise ValueError("query appears as an answered demonstration")
        # No gold-bearing keys, IDs, statuses, or offline functions flow to scorer.
        t = scorer(q) if scorer is not None else {"prediction": None}
        pred = t["prediction"]
        if pred is not None and (type(pred) is not int or not -7 <= pred <= 7):
            raise ValueError("invalid scalar/refusal prediction")
        if "scores" in t:
            checked_logits(t["scores"], 16)
        diagnostic = offline_prefixes(q, t, execute) if execute is not None else {}
        if permute_demos and scorer is not None:
            perm = scorer({"demos": [d for d in reversed(q["demos"])], "query": q["query"]})
            other = perm["prediction"]
            if other is not None and (type(other) is not int or not -7 <= other <= 7):
                raise ValueError("invalid permuted scalar/refusal prediction")
            robust.update(rows=1, scalar_same=int(other == pred))
            if execute is not None:
                robust["top32_order_same"] += rank_programs(t) == rank_programs(perm)
        else:
            other = None
        r = ref.classification(q["demos"], q["query"])
        state, expected = STATUSES[r.status], r.answer
        if state != row["status"] or expected != row["answer"]:
            raise ValueError(f"sealed key fails independent version-space check: {row['id']}")
        if permute_demos and scorer is not None:
            robust["scalar_permuted_exact"] += other == expected
        for group in ("total", state):
            counter_add(by_status[group], pred, expected, state)
        by_parent[row["parent"]].append((pred == expected, expected is not None))
        for k,d in diagnostic.items():
            for v in ("consensus","first_supported"):
                for group in ("total", state):
                    counter_add(offline_totals[k][v][group], d[v], expected, state)
                alt_parent[k][v][row["parent"]].append((d[v] == expected, expected is not None))
            if not set(d["supported_outputs"]).issubset(r.possible):
                raise ValueError("supported candidate contradicts complete independent reference")
            budget[k].update(rows=1, programs=d["checked"], supported=d["supported"],
                             demo_evaluations=d["demo_evaluations"], query_evaluations=d["query_evaluations"],
                             rows_with_support=bool(d["supported"]), rows_with_consensus=d["consensus"] is not None)
        rows.append(dict(id=row["id"], parent=row["parent"],status=state,target=expected,prediction=pred,
                         exact=pred == expected,compatible_behaviors=r.compatible_behaviors,
                         offline_prefixes=diagnostic))
    pairs = report_pairs(by_parent)
    offline = {}
    if execute is not None:
        for k in KS:
            sub = {}
            for v in ("consensus","first_supported"):
                pp = report_pairs(alt_parent[k][v])
                sub[v] = dict(results=offline_totals[k][v], parents=pp,
                              complete_pairs=sum(v["pair"] for v in pp.values()),
                              complete_supported_pairs=sum(v["pair"] and v["supported_pair"] for v in pp.values()))
            offline[k] = dict(work=budget[k], **sub)
    return dict(results=by_status,parents=pairs,complete_pairs=sum(v["pair"] for v in pairs.values()),
                complete_supported_pairs=sum(v["pair"] and v["supported_pair"] for v in pairs.values()),
                offline_only=offline,permutation=dict(robust),details=rows)


def run(a):
    start, wall = process_time(), perf_counter()
    rows,digest,retrieval = split_fields(a)
    weight_sha=cfg=scorer=execute=None
    if a.mode == "model":
        import torch
        from train_neural_hidden_rule_program import load_model, score_row
        from vm_hidden_rule_program_data import execute
        torch.set_num_threads(a.threads)
        torch.set_num_interop_threads(1)
        net,cfg=load_model(a.weights)
        if cfg["seed"] != a.seed:
            raise ValueError("weight seed doesn't match requested arm")
        weight_sha=sha256(a.weights.read_bytes()).hexdigest()
        scorer=lambda q: score_row(net,q)
    elif retrieval is not None:
        scorer=lambda q: {"prediction":retrieval.run(q,prior_only=a.mode=="prior")}
    report=assess(rows,scorer,execute=execute,permute_demos=a.permute_demos)
    report.update(mode=a.mode,seed=a.seed,config=cfg,fixture_sha256=digest,weights_sha256=weight_sha,
                  cpu_seconds=process_time()-start,wall_seconds=perf_counter()-wall,
                  offline_policy="prefix consensus/first are diagnostics, not production acceptance",
                  factorial_scores_per_model_row=3024 if execute else 0)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    temp=None
    try:
        with NamedTemporaryFile(mode="w",encoding="utf-8",dir=a.out.parent,delete=False) as f:
            temp=Path(f.name)
            json.dump(report,f,allow_nan=False,indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.link(temp,a.out)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    print(json.dumps({"mode":a.mode,"results":report["results"],
                      "complete_pairs":report["complete_pairs"]}))


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path)
    p.add_argument("--fixture",type=Path)
    p.add_argument("--fixture-sha")
    p.add_argument("--expected-rows",type=int)
    p.add_argument("--parents",type=int,default=32)
    p.add_argument("--fit-parents",type=int,default=256)
    p.add_argument("--seed",required=True,type=int,choices=(37,83))
    p.add_argument("--mode",required=True,choices=("model","nearest","prior","audit"))
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--permute-demos",action="store_true")
    a=p.parse_args()
    if bool(a.weights)!=(a.mode=="model") or (a.fixture is not None and not (a.fixture_sha and a.expected_rows)):
        p.error("weights and seal parameters do not match mode")
    run(a)
