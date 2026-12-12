# RC1 | Which signs remain possible when one response may be wrong?

[RX1](../affine-one-error-r3/README.md), commit `fd3f13a8088ec6d4d6fd3e00d27021a7f93aa933`, counts assignments when all observed tables are affine or empty. RC1 handles **all** two-sign response tables in a smaller frame, but only returns feasibility, uniqueness, forced signs and a necessary omission. It does not claim model counts, a confidence score, semantic truth or correction beyond the stated budget.

## Contract and examples

`solve(n, rows, errors=1)`: n=2…64, up to 256 distinct unordered vertex pairs, errors a plain integer 0 or 1. Each row in the tuple of rows is itself a plain tuple (i,j,u,v,A,directed,y). The distinct indices i,j are ordered for arithmetic. Offsets 0≤u,v<2^32, |A|<2^32 and an observed |y|<2^64 are plain integers; directed is a boolean. A None response is erased and imposes no constraint; zero is observed. For an unknown vector of signs in {−1,+1}^n the arithmetic value is

    d = A + s_i u − s_j v.

Compare y with d if directed, otherwise |d|. Edge coefficients can differ across records. All measurements must refer to the same latent sign context. Each distinct logical response may contribute at most one disagreement regardless of how many primitive constraints it imposes. An endpoint pair, including its reverse, can only occur once; this guard cannot authenticate independent source provenance. Unsupported types or bounds raise ValueError.

* `inconsistent`: no vector within budget; forced, witness and essential_omission are None.
* `unique`: one vector; witness and forced both return it.
* `ambiguous`: witness is None and forced contains a tuple. Each entry is −1 or +1 if that coordinate is the same in **every** solution, else None. No arbitrary representative is preferred. Unforced signs need not be independent.
* For either satisfiable status, `essential_omission` is the original zero-based row ID (including preceding erasures in the numbering) iff all feasible vectors must disagree with that observation. Otherwise it is None. This is not a reason to edit a source.

```python
from d12xa3_role_compat import solve
imp = (0,1,1,1,1,False,1)       # all except (+,−)
pin = (0,2,3,1,0,True,2)        # signs 0 and 2 both positive
bad = (1,2,1,1,1,True,0)        # signed value is always odd
assert solve(3,(imp,pin,bad),0)["status"] == "inconsistent"
r = solve(3,(imp,pin,bad),1)
assert r["witness"] == (1,1,1) and r["essential_omission"] == 2
conflict = (1,2,3,1,0,True,-4)
assert solve(3,(imp,pin,conflict),1)["forced"] == (None,None,1)
```

For the single three-cell relation |1+s₀−s₁|=1 both signs can separately take either value. The pair (+,−) is still forbidden with no errors. The tuple of forced coordinates cannot replace the original constraint system.

## Proof

Each forbidden endpoint pair (a,b), viewed as literals “i has sign a” and “j has sign b”, becomes the binary clause ¬a ∨ ¬b, i.e. implications a→¬b and b→¬a. All clauses of one response remain together. An observed impossible value forbids all four combinations. Use transitive closure, with a bitset per literal. A formula is impossible iff for some variable both signs imply their opposites. Otherwise no strongly connected component contains complementary literals. Assign complementary components consistently via reverse topological order of the implication DAG (a sink may be made true and its complementary source false, removing both). This yields a model.

In a satisfiable formula a literal a is impossible iff a reaches ¬a. Necessity of rejecting that path is immediate. Conversely adding the unit a adds just ¬a→a. If a did not already reach ¬a, this new arc cannot complete a cycle, so the formula remains satisfiable. This is a test of one literal at a time, not an invalid attempt to express an arbitrary long disequality as a single binary clause.

Compute projections of the complete formula and, for errors=1, every formula omitting the entire clause group of one observed answer. Their union is exactly the set of feasible assignments within the budget, projected coordinate by coordinate. Including the complete formula also covers M=0. All coordinates forced means the nonempty union has exactly one assignment. When the complete formula is inconsistent, models of different single deletions are disjoint: any model satisfying both would satisfy every original row. Consequently exactly one satisfiable deletion proves one essential wrong response, even if the signs themselves are still ambiguous.

With M observed answers, the implementation performs at most M+1 closures, each with O(n²) bitset updates on 2n-bit rows plus clause construction. The solver enumerates omissions, not exponentially many sign states. This is a bounded reference, not a performance benchmark.

## Why no exact count is returned

Already the three-cell relation |1+s_i−s_j|=1 forbids (+,−). On a bipartite graph represent a chosen left vertex by + and a chosen right vertex by −. One such weak answer per edge is exactly the independent-set condition. For an arbitrary simple graph use one fresh sign t_i per vertex and the centered response |s_i−t_i|=2 to force t_i=−s_i. Orient each edge once, say i<j, and impose |1+s_i−t_j|=1. Precisely the case of two chosen positive main signs is forbidden. Each independent set has one unique extension to the copy vertices, and all endpoint pairs remain distinct.

Even a hypothetical counter only returning the number of states **within one error** would recover that clean count: add one fresh pair with the impossible directed observation 1+s−t=0. This consumes the sole allowed error and leaves four choices of fresh signs. Divide the new count by four. This is an exact reduction for the family as the bound grows, not an asymptotic claim about one fixed 64-vertex instance, an approximation theorem or a claim that RX1 counts these nonaffine relations.

## Frozen controls

The harness reused RX1's 480 controls and all 36 n=8 timing inputs as correctness fixtures, without retiming. Every sign vector was enumerated directly, 29,376 in total, with both budgets checked. “Essential” is the number of instances with an unavoidable omission; “forced” sums individual forced coordinates over satisfiable instances only.

| Realized rows | Error budget | Inconsistent | Ambiguous | Unique | Essential | Forced |
|---|---:|---:|---:|---:|---:|---:|
| Affine or empty only, 490 |0|253|209|28|0|338|
| Affine or empty only, 490 |1|144|320|26|103|353|
| At least one three-cell, 26 |0|20|6|0|0|12|
| At least one three-cell, 26 |1|17|9|0|3|10|

The previously unsupported subset has **no unique full-vector cases** in either budget. Changing the budget can convert impossible to unique or ambiguous, or unique to ambiguous; totals are not accuracy. Ten malformed controls were refused. A separate deterministic test enumerated all 74 simple labeled graphs on 2, 3 and 4 vertices, with 597 independent sets, checking the two reductions over 16,928 clean and 67,712 extended sign vectors.

## Joint target support: do not combine different omissions

Per-vertex projections cannot decide every requested expression. The separate `d12xa3_pairs.query(n, rows, target, errors=1)` accepts **the same** observation frame, and a six-field target (i,j,u,v,A,directed). Use distinct endpoints. The requested expression is not another observation, and may use a measured or unmeasured endpoint pair. The returned `pairs` are the jointly attainable ordered signs; `values` are the distinct signed or absolute outputs over those pairs. The status is `certain` for one possible numeric value, `uncertain` for several and `inconsistent` for no worlds. `role_certain` requires one pair, not just a numeric singleton. `neither_forced` means each endpoint can take either sign. Empty support certifies neither kind of certainty.

### Two pins in one formula

Fix **one** satisfiable omission subproblem F, including the no-omission case. Two literals p,q are jointly possible iff the original implication graph has no paths

    p → ¬p,      q → ¬q,      p → ¬q.

By contraposition the last path exists exactly when q→¬p does. First pin p: adding ¬p→p is safe by the single-pin test. Under this pin, q is impossible exactly when q now reaches ¬q. A new simple path of this kind must use the added arc once, requiring both q→¬p and p→¬q in the original graph. This proves sufficiency and necessity. Run the test **before** unioning supports across omission choices; never pair two signs justified only by incompatible deletions. The solver computes reachability once per subproblem and checks the four possible ordered sign pairs. It does not assume a product of sign marginals.

```python
from d12xa3_pairs import query
rows = ((0,1,3,1,0,True,-4), (1,2,3,1,0,True,2))
q = query(3, rows, (0,2,1,1,1,False))
assert q["pairs"] == ((-1,-1), (-1,1), (1,1))
assert q["neither_forced"] and q["values"] == (1,)
assert query(3, rows, (2,0,1,1,1,False))["values"] == (1,3)
```

The first answer pins signs 0,1 to (−,+); the second pins 1,2 to (+,+). To make sign 0 positive requires dropping the first observation, while sign 2 negative requires dropping the second. The combination (+,−) wrongly needs two omissions, so |1+s₀−s₂| is certain despite neither queried sign being forced. Reversing the query is not an innocuous rewrite.

A different control uses two disjoint observation paths 0→1→3 and 0→2→3, each enforcing equality then opposition by absolute differences of 0 and 2. Even after one deletion, signs 0 and 3 must be opposite, but global reversal is invisible. Their absolute gap is fixed at 2 while their signed difference has support {−2,+2}. A forced answer is not proof of a forced role.

### Minimal example: mixing distinct omissions only

With error budget zero there is just one formula: W=C by construction. Missing correlations can still produce J≠W, as in the single three-cell implication. Under one allowed error, if M≤1, every sign vector is feasible by omitting the sole observation if necessary. Hence an obstruction caused by mixing different omissions needs at least two observed logical answers and, with the distinct unordered pair rule, at least three vertices. This is not a claim for repeated measurements of one pair.

The two-pin example above attains these minima with an unmeasured target 0→2. For any two binary relations on 0–1 and 1–2, let L be the first relation's projection on sign 0 and R the second's projection on sign 2. Write V={−1,+1}. Satisfying either relation is sufficient under one error, so

    J = W = (L × V) ∪ (V × R).

The within-drop products are already exact for each one-row subproblem; the clean product is contained in that union. The global Cartesian projection C strictly exceeds it exactly when **both L and R are nonempty singletons**. If one is empty only the other disjunct survives, and if either is V all four pairs survive. When both are singletons the joint set contains three pairs and C all four.

In particular L={−1}, R={+1} excludes (+,−). For |A+u s₀−v s₂| to be constant on three of four sign pairs but not all four, neither coefficient can vanish, and the three signed values must include a repetition (only two real values can have the same absolute magnitude). With positive coefficients a repeat forces u=v, when the signed values are A twice and A±2u once each. Equality of the magnitude of A with one extreme requires A=±u. For the missing (+,−) pair it is A=u. The unit target therefore has the smallest positive integer coefficients. The observed 3,1 weights were not required to be minimal; 2,1 with directed answers −3 and 1 works too.

The independent [truth-table check](d12xa3_mix_proof.py) imports no solver. It verifies all 16×16 binary relation choices, a superset of realizable arithmetic observations. It finds 36 strict mixing choices (28 with consistent clean evidence), nine losing the certainty of this unit shifted target (seven with consistent clean evidence), and tests 2,160 small coefficient controls. The algebra, not that bounded grid, proves the coefficient restriction.

### Finite diagnostic

Every ordered query i<j on the 516 previous small inputs was checked against direct enumeration, along with four requested formulas and both error budgets: 5,488 pairs × 4 × 2 = 43,904 projections. A pair is “measured” if an original non-erased row names the endpoints in either order; it need not measure the requested expression. An “unmeasured” pair may include an erased row. This is not an independent test split. Many queries share the same synthetic frame.

For a given omitted row d, let J_d be joint support and C_d the Cartesian product of its two projections. Compare J=∪J_d, W=∪C_d, and C, the Cartesian product of projections **after** union. Then J⊆W⊆C. W can already lose within-omission correlations. C can add further combinations that require different omissions.

| Budget | Pair scope | All | Feasible | Single pair | Neither forced | J≠W | W≠C | J≠C |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
|0|Measured|2,154|362|256|21|11|0|11|
|0|Unmeasured|3,334|1,469|383|762|0|0|0|
|1|Measured|2,154|818|377|289|77|29|106|
|1|Unmeasured|3,334|2,244|315|1,588|127|109|236|

These strict-inclusion event counts happen to add in these rows, not an asserted identity for arbitrary systems. The receipt's `lost_clean_consistency` counter means feasible **only after** allowing one error (456 measured and 775 unmeasured), not that a clean solution was removed by a larger budget.

For the **2,244 feasible unmeasured** pairs under one allowed substitution:

| Target | Certain numeric | Certain with neither sign forced | Certainties W misses | Additional certainties C misses | Certain under clean only, now uncertain |
|---|---:|---:|---:|---:|---:|
|3sᵢ−sⱼ|315|0|0|0|282|
|sᵢ−sⱼ|317|2|2|0|282|
|abs(sᵢ−sⱼ)|321|6|6|0|282|
|abs(1+sᵢ−sⱼ)|546|57|25|32|374|

“Additional” compares W to C after W itself was sufficient for that numeric target. The last column compares against the smaller, zero-error model, not known mistakes of real people. In particular, zero-error-only would declare 543 shifted targets certain, but 374 of those are not invariant when one error is possible. The two budgets can have similar counts of certainties while certifying quite different queries. No selection or optimization used these results.

Pair projection stream SHA-256 `e67eed93732e3494c6093816569cafcb435321fb26e51463a66811cce37a168c`. Full counters, fixed examples and six malformed controls are retained in [pair-verification.json](pair-verification.json).

## Replay

CPython 3.12.16, standard library, assertions enabled. Use the exact adjacent generator with no altered seeds, replacement rows or late selection. The generator verifies every byte through EOF, and the checker asserts both file digests before use.

```sh
set -eu
sha256sum -c SHA256SUMS
d=$(mktemp -d)
cp ../affine-one-error-r3/d12xa3_rxdata.py d12xa3_*.py verification.json pair-verification.json minimality.json "$d/"
cd "$d"
python3 -B d12xa3_rxdata.py --out data.json --threads 1
python3 -B d12xa3_rc1.py --controls data.controls.jsonl --timing data.timing.jsonl --out proof.json --threads 1
cmp verification.json proof.json
python3 -B d12xa3_pair_check.py --controls data.controls.jsonl --timing data.timing.jsonl --out pair.json --threads 1
cmp pair-verification.json pair.json
python3 -B d12xa3_mix_proof.py --out tiny.json --threads 1
cmp minimality.json tiny.json
```

Control bytes SHA-256 `92198f0a1f9d6c9e98e3fe672df286b4d62763230bc8e9a09e4fd57e2f2bc167`; timing-input bytes `b7fd26a3fa034d5cb6f4622ff22446b44f0eca19d17919bf3e63150e397ae690`. Status stream `0655d0f778908ffadee8b1ecad499c7b0c9426bcb12a1b2ecbcad715da162480`. No external source, fit or held-language claim.

Independent verification receipts:

* Sign statuses and exact reductions, SHA-256 `0a1564352ec3bd0058aff906dd722705a1cb768875cf2f3a0a3f4cf08f292e5f`.
* Every joint projection plus 56 additional orientation/omission controls, SHA-256 `045cd5f4834f1c1fbd689a1ef8985d9d514337b3ad91ca18f0659a23239e3192`. Across all 43,904 target queries (both budgets, measured and unmeasured pairs, all four formulas), 5,928 numeric singletons include 5,324 jointly fixed roles and 156 numerically invariant targets with neither endpoint sign individually forced. The remaining 448 numeric singletons have only one endpoint forced. These are correlated diagnostic queries, not independent examples.
