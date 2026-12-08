"""Matched audit of optional scratch order; independent host math labels only."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import torch

from audit_adaptive_rational_input import load_stack
from experimental_neural_radical_interval import pack_bound
from learned_radical_crossfield import compare_crossfields, compare_crossfields_wide
from learned_radical_field import RadicalField
from train_value_support_verifier import atom
from vm_neural_inequality_oracle import _compare, _cut


def audit(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    raw = a.fixture.read_bytes()
    seal = sha256(raw).hexdigest()
    if seal != a.expect_sha:
        raise ValueError("unexpected sealed panel bytes")
    rows = json.loads(raw)
    ties = sum(row["sign"] == 0 for row in rows)
    if len(rows) < 32 or ties < 6 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("insufficient unique cases or ties")
    _, backend, routes, *_ = load_stack(a.stack, a.seed)
    modes = ("wide", "sparse") if a.match_sparse else ("baseline", "wide")
    counts = {mode: Counter() for mode in modes}
    errors = Counter()
    details = []
    started = process_time()
    for i, row in enumerate(rows):
        regs = [dict(zip(("p", "q", "d"), row[key], strict=True)) for key in ("left", "right")]
        if type(row["sign"]) is not int or row["sign"] not in (-1, 0, 1):
            raise ValueError("bad sealed label")
        if _compare(*map(_cut, regs)) != row["sign"]:
            raise ValueError("independent oracle disagreement: " + row["id"])
        l, r = ([pack_bound(x, a.width) for x in row[key]] for key in ("left", "right"))
        d, e = (RadicalField(v[2], backend, routes, fast=True) for v in (l, r))
        out = {}
        for mode in (modes if i % 2 == 0 else modes[::-1]):
            method = compare_crossfields
            if mode != "baseline":
                def method(l, d, r, e):
                    return compare_crossfields_wide(l, d, r, e, engine="sparse" if mode == "sparse" else "schoolbook")
            t = perf_counter()
            u = method(tuple(l[:2]), d, tuple(r[:2]), e)
            wall = perf_counter() - t
            if u["status"] not in ("ok", "refused") or (u["status"] == "refused") != (u["sign"] is None):
                raise ValueError("invalid comparison result")
            if mode != "baseline" and not 0 <= u["scratch_max_bits"] <= u["scratch_cap_bits"]:
                raise ValueError("scratch cap violated")
            exact = u["status"] == "ok" and u["sign"] == row["sign"]
            c = counts[mode]
            c.update(n=1, exact=int(exact), wrong=int(u["status"] == "ok" and not exact),
                     refused=int(u["status"] == "refused"), verified_ties=int(exact and row["sign"] == 0),
                     calls=u["calls"], products=u.get("comparison_products", 0), wall_seconds=wall)
            for counter in ("product_iterations", "zero_multiplier_columns_skipped", "schoolbook_iterations_estimate"):
                c[counter] += u.get(counter, 0)
            c["scratch_max_bits"] = max(c["scratch_max_bits"], u.get("scratch_max_bits", 0))
            if u.get("reason"):
                errors[(mode, u["reason"])] += 1
            out[mode] = dict(u, hit=exact, seconds=wall)
        details.append(dict(id=row["id"], gold=row["sign"], **out))
        print(row["id"], *(out[mode]["status"] for mode in modes), flush=True)
    baseline, candidate = modes
    b, w = counts[baseline], counts[candidate]
    lost = [row["id"] for row in details if row[baseline]["hit"] and not row[candidate]["hit"]]
    parity = all((r[baseline]["status"], r[baseline]["sign"], r[baseline]["reason"]) ==
                 (r[candidate]["status"], r[candidate]["sign"], r[candidate]["reason"]) for r in details)
    passed = (not lost and w["wrong"] == 0 and w["verified_ties"] == ties and 10*w["exact"] >= 9*len(rows)
              and (not a.match_sparse or (parity and w["product_iterations"] < b["product_iterations"])))
    atom(a.out, dict(seed=a.seed, width=a.width, fixture_sha=seal, ties=ties, lost=lost, gate=passed, matched_parity=parity,
                     results=counts, refusal_reasons={":".join(k): n for k, n in errors.items()},
                     details=details, cpu_seconds=process_time()-started))
    print(json.dumps(dict(results=counts, gate=passed), sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--seed", type=int, choices=(37, 83), required=True)
    p.add_argument("--width", type=int, choices=(24, 30), required=True)
    p.add_argument("--stack", type=Path, default=Path("checkpoints"))
    p.add_argument("--expect-sha", required=True)
    p.add_argument("--match-sparse", action="store_true")
    for name in ("fixture", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    audit(p.parse_args())
