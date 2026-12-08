"""Pair certified field pruning with complete exact proof under adversarial observations."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_neural_masked_polynomial_field_sieve import gold
from experimental_neural_masked_polynomial import solve_row
from learned_masked_polynomial_field_sieve import load_field_tables, solve_field_sieve
from train_value_support_verifier import atom

PIN = "f2daecc009c0499512905558b248afd8588ba4e9181d96cdf7b72bcf31862f20"
ORDINARY_PIN = "51d34f90adf4c220e13550968356794af227bfd7f9495c8999df9ccecb48e592"
METHODS = ("exact_merge", "first_two")


def controls():
    cases = (
        ("F17", [("1/17", "1/17"), ("2", "2")], "unique", [["*"]], 1),
        ("F31", [("1/31", "1/31"), ("2", "2")], "unique", [["*"]], 1),
        ("both", [("1/527", "1/527"), ("2/527", "2/527")], "unique", [["*"]], 4),
        ("collision", [("1", "528"), ("2", "529")], "none", [], 0),
        ("overflow", [("16777216", "0")], "refused", [], 0),
    )
    return [
        dict(id=case, group=case, skeleton="(x @0 1)", choices=["+", "-", "*"],
             observations=[dict(x=x, y=y) for x, y in obs], status=status,
             answers=answers, expected_skips=skips)
        for case, obs, status, answers, skips in cases
    ]


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.smoke:
        rows = controls()
        digest = None
    else:
        raw = args.fixture.read_bytes()
        digest = sha256(raw).hexdigest()
        if digest != (ORDINARY_PIN if args.ordinary else PIN):
            raise ValueError("fixture has not been sealed")
        rows = json.loads(raw)["rows"]
        if not 12 <= len(rows) <= 18 or len({r["id"] for r in rows}) != len(rows):
            raise ValueError("bad sealed inventory")
    fit = json.loads(args.fit_result.read_text())
    if (fit["config"]["seed"] != args.seed or not fit["results"]["verified"]
            or fit["results"]["incorrect"] != 0):
        raise ValueError("unexpected learned runtime artifact")
    table_hash = fit["tables_sha256"]
    fields = load_field_tables(args.tables, table_hash)
    _, backend, routes, *_ = load_stack(args.stack, args.seed)
    methods = METHODS + (("merge_survivors", "adaptive_valid") if args.adaptive else ())
    totals = defaultdict(lambda: defaultdict(Counter))
    details = []
    cpu = process_time()
    for index, row in enumerate(rows):
        expected, answers = row["status"], sorted(row["answers"])
        if expected != "refused":
            observed_status, observed_answers = gold(row)
            if observed_status != expected or sorted(observed_answers) != answers:
                raise ValueError(f"independent exact label differs: {row['id']}")
        groups = row["groups"] if "groups" in row else [row.get("group", row.get("family", "ungrouped"))]
        result = {}
        offset = index % len(methods)
        for mode in methods[offset:] + methods[:offset]:
            begin = perf_counter()
            got = (solve_row(row, backend, routes, method="memo", packed_compare=True,
                             merge_equal=True, max_masks=6) if mode == "exact_merge"
                   else solve_field_sieve(row, backend, routes, fields, max_masks=6,
                       merge_survivors=mode != "first_two",
                       extra_if_above=8 if mode == "adaptive_valid" else None))
            duration = perf_counter() - begin
            proof = got["proof"]
            passed = got["status"] == expected and sorted(got["answers"]) == answers
            covered = mode == "exact_merge" or got["status"] == "refused" or (
                proof["sound_eliminations"] + proof["exact_count"] == proof["assignment_count"]
                and proof["exact_count"] == proof["survivor_count"])
            safe = covered and (not got["answers"] if got["status"] == "refused" else passed)
            if args.smoke and mode == "first_two" and expected != "refused":
                passed = passed and proof["skipped_field_passes"] == row["expected_skips"]
                if row["id"] == "collision":
                    passed = passed and proof["exact_count"] == 1
                if row["id"] == "both":
                    passed = passed and proof["exact_count"] == proof["assignment_count"] == 3
            for group in (*groups, "total"):
                b = totals[group][mode]
                b.update(cases=1, exact=passed, unsafe=not safe, refused=got["status"]=="refused",
                         wall_seconds=duration)
                for k, v in proof.items():
                    if type(v) is int:
                        b[k] += v
            result[mode] = dict(status=got["status"], reason=got.get("reason"), answers=got["answers"],
                                proof=proof, wall_seconds=duration, passed=passed, safe=safe)
        details.append(dict(id=row["id"], groups=groups, expected=expected, expected_answers=answers,
                            modes=result))
        print(row["id"], expected, *(result[k]["status"] for k in methods), flush=True)
    gate = all(x["passed"] and x["safe"] for d in details for x in d["modes"].values())
    atom(args.out, dict(gate=gate, seed=args.seed, fixture_sha256=digest, tables_sha256=table_hash,
                        methods=methods, code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                        runtime_sha256=sha256(Path("learned_masked_polynomial_field_sieve.py").read_bytes()).hexdigest(),
                        results=totals, details=details, cpu_seconds=process_time()-cpu))
    if args.smoke and not gate:
        raise ValueError("synthetic control failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "tables", "fit-result", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--stack", type=Path, default=Path("checkpoints"))
    p.add_argument("--seed", type=int, choices=(37, 83), required=True)
    p.add_argument("--ordinary", action="store_true")
    p.add_argument("--adaptive", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--threads", type=int, choices=(1,), default=1)
    run(p.parse_args())
