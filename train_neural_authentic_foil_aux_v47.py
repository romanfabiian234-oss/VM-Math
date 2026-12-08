"""Evidence-first V47 gate; never launch a fit on an inadequate foil cohort.

The candidate intervention is a .25 detached-vs-linked auxiliary for depth=2
and its three distinct physical pointers, not operators. Both candidate arms
would use identical original V46 linked-model losses, rows and 8 foil samples.
No model or checkpoint is created by this preflight.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

SCHEMA = "vm-neural-authentic-foil-aux-v47"
ARM_CHOICES = ("active", "detached")
OP_SYMBOLS = ("+", "-", "*")
MIN_ROWS = 48
MIN_PER_SECOND_OPERATOR = 8
VISIBLE_MENTIONS = (4, 5)


def _canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(x):
    return sha256(x).hexdigest()


def _overlap(eligible, other):
    other_ids = {r["id"] for r in other}
    other_text = {r["text"] for r in other}
    by_id = sorted(r["id"] for r in eligible if r["id"] in other_ids)
    by_text = sorted(r["id"] for r in eligible if r["text"] in other_text)
    return dict(id_matches=len(by_id), identical_text_matches=len(by_text),
                id_match_sha256=_sha(_canonical(by_id)), text_match_ids_sha256=_sha(_canonical(by_text)))


def preflight(source):
    from vm_authentic_foil_plan_data_v47 import foil_rows
    from vm_authentic_pair_op_data_v41 import training_rows as first_rows
    from vm_authentic_continuation_op_data_v46 import training_rows as second_rows
    from vm_gsm8k_two_step_plan_data import SOURCE_SHA256

    source_digest = _sha(source.read_bytes())
    if source_digest != SOURCE_SHA256:
        raise ValueError("expected pinned official GSM8K TRAIN data")
    eligible = list(foil_rows(source_path=source, max_visible_mentions=5, require_v41_disjoint=False))
    if len({r["id"] for r in eligible}) != len(eligible):
        raise ValueError("duplicate eligible TRAIN IDs")
    ops = Counter()
    mentions = Counter()
    for r in eligible:
        spans = r["numeric_char_spans"]
        n = len(r["numeric_token_indices"])
        plan = r["plan"]
        if (n not in VISIBLE_MENTIONS or len(spans) != n or len(plan) != 5
                or len(set(plan[::2])) != 3 or any(type(i) is not int or not 0 <= i < n for i in plan[::2])
                or any(op not in OP_SYMBOLS for op in plan[1::2])
                or set(r["foil_pointers"]) != set(range(n))-set(plan[::2])):
            raise ValueError("invalid original foil scope or exact pointer inventory")
        if any(not 0 <= a < b <= len(r["text"]) or not r["text"][a:b].isascii()
               or not r["text"][a:b].isdigit() for a,b in spans):
            raise ValueError("invalid physical TRAIN numeral span")
        mentions[n] += 1
        ops[plan[3]] += 1
    overlaps = {"V41_first_pair_train": _overlap(eligible,first_rows(source=source)),
                "V46_second_step_train": _overlap(eligible,second_rows(source=source))}
    deficits = {
        "rows": max(0, MIN_ROWS-len(eligible)),
        "per_second_operator": {op:max(0,MIN_PER_SECOND_OPERATOR-ops[op]) for op in OP_SYMBOLS},
    }
    passed = deficits["rows"] == 0 and not any(deficits["per_second_operator"].values())
    return dict(schema=SCHEMA, status="eligible_no_fit" if passed else "blocked_insufficient_original_train_foils",
                source_split="official TRAIN only", source_sha256=source_digest,
                gates=dict(passed=passed, minimum_rows=MIN_ROWS, minimum_per_second_operator=MIN_PER_SECOND_OPERATOR,
                           allowed_visible_counts=list(VISIBLE_MENTIONS), deficits=deficits),
                results=dict(eligible_rows=len(eligible),
                             by_visible_count={str(n):mentions[n] for n in VISIBLE_MENTIONS},
                             by_second_operator={op:ops[op] for op in OP_SYMBOLS}, overlap=overlaps,
                             cohort_sha256=_sha(_canonical(eligible))),
                intended_recipe=dict(backbone="linked V45", base_objective="identical V46",
                                     additional_examples_per_update=8, class_draws="3/3/2 rotating",
                                     added_depth_pointer_weight=.25, added_operator_weight=0.,
                                     same_rows_and_losses_except_aux_gradient=True),
                model_initialized=False, optimizer_steps=0, snapshots_written=0, weights_written=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=ARM_CHOICES, required=True)
    parser.add_argument("--seed", type=int, choices=(37,83), required=True)
    parser.add_argument("--parents", type=int, default=216)
    parser.add_argument("--steps", type=int, default=650)
    parser.add_argument("--threads", type=int, choices=(1,2), default=1)
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    if not 1 <= a.steps <= 650 or a.parents < 24 or a.parents % 24:
        parser.error("bounded policy: steps 1..650 and complete 24-layout parent blocks")
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out/"resume.pt").exists() or any(a.out.glob("weights*.npz")):
        raise FileExistsError("preflight will not touch an existing training directory")
    result = preflight(a.source)
    result["config"] = dict(arm=a.arm, seed=a.seed, parents=a.parents, steps=a.steps, threads=a.threads,
                            resume_requested=a.resume, code_sha256=_sha(Path(__file__).read_bytes()))
    tmp = a.out/"result.tmp"
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n")
    tmp.replace(a.out/"result.json")
    print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
    return 0 if result["gates"]["passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
