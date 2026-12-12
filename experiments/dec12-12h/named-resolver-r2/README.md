# Named exact-plan resolver (opt-in)

This adapter joins already checked components. It **does not parse prose, infer bindings, invent counterfactuals, rank plans, repair a wrong premise or change any default**. A caller supplies the readings and candidate plans. The result is conservative: even if two candidates give the same integer here, differing signed functions remain ambiguous. A candidate is not discarded merely because it fails at the current numbers.

## Use

Python 3.10+ standard library. Keep [dimensions](../dimension-ceiling-r2/), [ordered probes](../ordered-probes-r2/) and the [signed executor](../fixed-rank-reachability-r2/) in sibling directories.

```sh
export PYTHONPATH="../dimension-ceiling-r2:../ordered-probes-r2:../fixed-rank-reachability-r2"
python3 -B -m unittest -v test_d12xar_resolve_plan_v2
```

```python
from d12xar_resolve_plan_v2 import solve

rows = (('crop', 24, 'apple'), ('elapsed', 2, 'hour'),
        ('period', 60, 'minute'), ('extra', 5, 'pear'))
slots = ('crop', 'elapsed', 'period')
pooled = (0, 1, 2, 2, 3)  # (crop * elapsed) / period
staged = (0, 2, 1, 3, 2)  # (crop / period) * elapsed

def inspect(*plans):
    return solve(rows, slots, 'target', 'apple', (('always', plans),))

assert inspect(pooled).answer == 48
assert inspect(staged).status == 'undefined'  # 24/60 not an integer
assert inspect(pooled, staged).status == 'ambiguous'
```

The order of rows is immaterial. The three **slot names**, in order, determine what a program index denotes. Goal is a fresh identifier, not a lookup for the last quantity. Names are ASCII lower-case identifiers matching `[a-z][a-z0-9_]*`. Containers are exact tuples, numbers exact signed Python ints, not booleans, strings or floats.

`solve(rows, slots, goal, output_unit, branches, *, compare=None, evidence=None)`:

* Each row is (name, displayed integer, unit), including unused decoys. No duplicate name, even at the same value. Supported multiplicative unit contract: **one** (dimensionless), **apple**, **pear**, **minute**, **hour**, **cent**, **dollar**. A dollar is 100 cents; an hour is 60 minutes. These conversions are declared, not inferred from matching dimensions. Apple and pear are separate type axes, not silently combined into a generic count. No offsets, percent, rates as input units, currencies other than the declared pair, or inferred entity identity.
* Canonicalize to the base axes (apple, pear, minute, cent) **before** all arithmetic and comparisons. Intermediate divisions must be exact in those coordinates. An output advertised as dollars or hours also requires an exact final display conversion. A real continuous rate could still make sense where this model returns undefined. Do not apply this contract if the intended operation is rounding, floor, ceiling, or continuous division.
* Unit None means the dimension **and scale** are unknown, not one. Unknown operands never receive a guessed multiplier. Dimension-only filtering uses `D.allows` on a larger space of integer-exponent assignments, so reported survivors in this case are an overapproximation, not asserted registered units. For several possible readings call separately per reading and retain the full statuses. No automatic union or vote. For partial dimensional alternatives with a supplied fixed priority, use the independent [possible/certain analyzer](../dimension-ceiling-r2/); that analyzer can remove arithmetically ineligible candidates before ranking, whereas this entry point deliberately does not.
* `branches` is a nonempty tuple of pairs (tag, nonempty tuple of programs). Without a comparison use `always`; with `compare=(left_name, right_name)` use explicit `lt`, `eq`, `gt` entries. Guard values must be comparable after conversion. A missing equality branch is not an else branch. Each plan=(i,j,k,u,v) uses each slot 0…2 exactly once, (i op u j) op v k. Codes 0/1/2/3 are +,−,×,exact÷; 4 and 5 in position v reverse subtraction and division. Negative answers are allowed.
* Without explicitly comparable observations leave `evidence=None`. The adapter does **not** supply missing responses, generate probes from a prompt, or assume a guard survives substitution. Optional evidence uses the exact dataclasses below. It is valid only when the same ordered function is being measured, not merely because different programs share an answer. This remains a caller attestation, not a fact derivable from the numbers.
* Use `raw` for exact signed integers or the literal string `undefined`, `symbol` for the fixed five-symbol encoding (symbol 4 is undefined, not raw integer 4). In either alphabet an omitted trial (None) denotes erasure, not an unlabelled Trial. The observed positions are a nine-tuple in the [fixed order](../ordered-probes-r2/). Budget is 0 or 1 arbitrary substitutions among observed coordinates. All compatible classes are intersected with the declared branch; the adapter never inserts a missing plan.

## Optional measured worlds

`Evidence(slots, goal, base_output, compare, branch, alphabet, budget, trials, same_function)` must attest `same_function=True`. Base output is the canonical unit corresponding to the requested display (e.g. minute for hour). Slots, goal, comparison operands and actual branch must match the current problem. Fields are required even when the caller supplies only a few observations. This is an explicit data contract, not authentication.

`trials` is a tuple of nine entries in the [code order](../ordered-probes-r2/). A whole entry of None is an erasure. Otherwise supply `Trial(rows, branch, response)`. For each observed entry the resolver checks the named input axes, canonical values at that exact position, branch tag and **recomputed comparison**. An external guard operand must keep the same canonical value and type. A measured row in minutes may legitimately correspond to a current hour value; a matching number in cents is not equivalent. Never silently drop a trial with a contradictory guard. The first invalid trial stops processing before decoding. Budget concerns response-symbol errors only, not errors in branch, bindings or units.

If both operands of a comparison are different input slots, all nine probes cannot stay on one natural branch. Each strict direction permits four or five of the fixed worlds; equality permits none. Erase inapplicable entries at collection time or decline to use probes. The distance-three promise for nine observations does not apply to an arbitrary subset. The decoder returns all classes compatible with observed positions and budget, then intersects the branch menu and dimensions. A coherent wrong teacher can still select a wrong plan. No returned result is a claim about unsupplied alternatives or intent.

**Result.** `status`, supplied `goal`, selected `branch` if known, surviving `classes` (exact algebra labels), `decoded` (number of probe-compatible classes before intersection, when checked), `canonical` for a determinate base integer, `answer` only on success. Invalid structure, unsupported vocabulary and invalid plan indices raise ValueError.

| Status | Meaning |
|---|---|
| duplicate_binding / goal_conflict / missing_reference | No unambiguous name environment |
| guard_unit_mismatch / missing_branch | Comparison invalid or no explicit matching case |
| unsupported_evidence | Lacks attestation or metadata, all trials erased, or unknown scale in supplied evidence |
| evidence_scope_mismatch | Roles, goal, guard, units, or actual measured worlds contradict the requested context |
| inconsistent_evidence | No candidate in the declared branch agrees within the response budget |
| incompatible_units | No remaining candidate satisfies the supplied dimensions |
| unknown_unit | A needed dimension or scale is unresolved |
| ambiguous | Multiple distinct signed partial functions survive, even if numerically tied |
| undefined | Unique function but undefined at these canonical inputs |
| inexact_display | Exact base answer not integral in requested display units |
| solved | One exact function, known compatible units, valid stages and integral displayed result |

Tests cover 125 signed triples × 80 functions, all 144 ordered aliases, coherent rescaling, missing equality, coincident values, one undefined rival, scope mismatches and malformed data. These are interface regressions only.

## Why trial scope matters

Run `python3 -B d12xar_resolve_scope.py --out <new-file.json>` with the same sibling imports. This diagnostic alone simulates known responses. It enumerates all six ordered < comparisons on distinct slots; > reverses one. Each row below applies to three of the six comparisons using the **unchanged** nine probes, 80 possible arithmetic functions and a dimensionless test input. Equality has zero applicable coordinates, so cannot supply evidence here.

| Applicable positions | Alphabet | Identical pairs / 3,160 | Unique at zero errors | Unique clean word allowing one error | Can recover any one substitution |
|---:|:---|---:|---:|---:|---:|
| 5 | Raw | 68 | 64 | 53 | 35 |
| 5 | Five symbols | 70 | 60 | 32 | 4 |
| 4 | Raw | 81 | 61 | 42 | 32 |
| 4 | Five symbols | 91 | 44 | 13 | 0 |

The last three columns count functions out of 80. The last requires distance ≥3 from every other word on those observed coordinates, not just agreement on a clean vector. Full, numerically valid nine-coordinate words counted as wrong-scope batches in all 960 cases. Restricted candidate sets matched in all 1,920 budget checks. Prefer raw integers on incomplete observations if available. A smaller candidate inventory or a different mask needs its own comparison. The module returns status and compatible class identities; it does not assert a uniform correction radius or diagnose all simultaneous input defects.

This is the stricter second interface. A preliminary local version accepted a branch tag without recomputing it at each observed world. That test was insufficient, so this package does not expose that entry point.

An independently sealed 24-case interface fixture (not a language benchmark) passed after code freeze. It was sealed without reading the implementation, not necessarily before the code existed: 8 solved, 9 scope mismatches, 5 unsupported evidence requests, 1 inconsistent batch and 1 ambiguity. The summary includes the independent aggregate hash, not its per-case artifacts.


### Independent replay

With the same imports, run `python3 -B check_observed_worlds.py`. The 24 synthetic cases in `observed-world-cases.json` are byte-identical to the original pre-reading seal (SHA-256 `63e81743ca937827ad48a0f2ef18a99b774411004e68dc37b1ec77dfaac1160a`). Only file plumbing and output packaging changed for this portable checker. The module was frozen first. The independent observer sealed the cases at 19:02:24 UTC before reading the code, and replayed at 19:03:11 UTC on 2026-12-12.
