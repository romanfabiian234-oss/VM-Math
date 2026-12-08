"""Run sealed paired-inequality tests over frozen learned checkpoints."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import torch

from audit_adaptive_rational_input import load_stack
from experimental_neural_inequality_intersection import solve_intersection
from experimental_neural_rational_inequality import _endpoint
from train_value_support_verifier import atom
from vm_inverse_policy import load_policy
from vm_math_affine_neural_expression import parser_for
from vm_neural_inequality_oracle import _compare, _cut, equal_cut, classify_inequality
from vm_root_digit_policy import compile_policy, load_policy as load_digit


def contains(components, value):
    v = _cut(value)
    for c in components:
        lo, hi = c["lower"], c["upper"]
        low = 1 if lo is None else _compare(v, _cut(lo))
        high = -1 if hi is None else _compare(v, _cut(hi))
        if (low > 0 or low == 0 and c["lower_closed"]) and (high < 0 or high == 0 and c["upper_closed"]):
            return True
    return False


def probe_truth(chart, value):
    v = _cut(value)
    for i, x in enumerate(chart["cuts"]):
        z = _compare(v, _cut(x))
        if z == 0:
            return chart["cut_truth"][i]
        if z < 0:
            return chart["open_truth"][i]
    return chart["open_truth"][-1]


def same(got, want):
    if len(got) != len(want):
        return False
    for a, b in zip(got, want, strict=True):
        for key in ("lower_closed", "upper_closed"):
            if a[key] != b[key]:
                return False
        for key in ("lower", "upper"):
            if (a[key] is None) != (b[key] is None):
                return False
            if a[key] is not None and not equal_cut(a[key], b[key]):
                return False
    return True


def main(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    raw = a.fixture.read_bytes()
    seal = sha256(raw).hexdigest()
    if seal != a.expect_sha:
        raise ValueError("fixture not sealed")
    rows = json.loads(raw)
    if len(rows) < 16 or len({x["id"] for x in rows}) != len(rows):
        raise ValueError("independent breadth missing")
    _, backend, routes, *_ = load_stack(a.stack, a.seed)
    model, _ = load_policy(a.inverse)
    d, _ = load_digit(a.digits)
    table = compile_policy(d)
    syntax = parser_for(7 if a.seed == 37 else 23)
    modes = ("schoolbook", "sparse")
    counts = {m: Counter() for m in modes}
    details = []
    t = process_time()
    for i, row in enumerate(rows):
        charts = [classify_inequality(row[k]) for k in ("left", "right")]
        if len(row["probes"]) < 2:
            raise ValueError("unprobed region")
        for p in row["probes"]:
            expected = all(probe_truth(z, p["value"]) for z in charts)
            if expected != p["truth"] or expected != contains(row["components"], p["value"]):
                raise ValueError("independent probe disagrees with sealed region: "+row["id"])
        here = {}
        for mode in (modes if i%2==0 else modes[::-1]):
            started = perf_counter()
            z = solve_intersection(row["left"], row["right"], syntax, model, backend, routes,
                                   width=a.width, root_choose=lambda r: table[r], primitive_cross=True, engine=mode)
            wall = perf_counter()-started
            if z["status"] not in ("ok","refused") or (z["status"]=="refused" and z["components"]):
                raise ValueError("invalid or partial intersection")
            got = [dict(x, lower=_endpoint(x["lower"]), upper=_endpoint(x["upper"])) for x in z["components"]]
            hit = z["status"]=="ok" and same(got,row["components"])
            probes = sum(contains(got,p["value"])==p["truth"] for p in row["probes"]) if z["status"]=="ok" else 0
            c = counts[mode]
            c.update(n=1, exact=int(hit), wrong=int(z["status"]=="ok" and not hit), refused=int(z["status"]=="refused"),
                     probes=probes, probe_total=len(row["probes"]), wall_seconds=wall)
            for key, v in z["proof"].items():
                if type(v) is int:
                    if key.endswith("bits"):
                        c[key] = max(c[key],v)
                    else:
                        c[key] += v
            here[mode]=dict(status=z["status"],reason=z["reason"],components=got,proof=z["proof"],seconds=wall,exact=hit)
        details.append(dict(id=row["id"],expected=row["components"],modes=here))
        print(row["id"], *(here[m]["status"] for m in modes), flush=True)
    parity=all(same(x["modes"]["schoolbook"]["components"],x["modes"]["sparse"]["components"])
               and x["modes"]["schoolbook"]["status"]==x["modes"]["sparse"]["status"] for x in details)
    gate=parity and all(x["wrong"]==0 and x["exact"]==x["n"] and x["probes"]==x["probe_total"] for x in counts.values())
    atom(a.out,dict(seed=a.seed,width=a.width,fixture_sha=seal,results=counts,details=details,
                    gate=gate,matched_parity=parity,cpu_seconds=process_time()-t))
    print(json.dumps(dict(gate=gate,results=counts)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("fixture","inverse","digits","out"):
        p.add_argument("--"+n,required=True,type=Path)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--expect-sha",required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--width",type=int,choices=(24,30),default=24)
    p.add_argument("--threads",type=int,default=1)
    main(p.parse_args())
