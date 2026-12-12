# What can score reweighting fix? Exact sparse certificates

This is a failure-localization tool, **not** a new model. Suppose a decoder
picks the highest-scoring eligible path, breaking ties at the first original
path index. Several paths may realize the same desired function. Each path
has a fixed vector of expert scores. Allow ANY nonnegative mixture of the
experts with weights summing to 1, chosen for one record at a time with
knowledge of its correct function. Can that decoder be made correct?

## Reproduce the portable work (Python 3.12, standard library)

Run in this directory:

```sh
python -B d12xar_cone_tests_v2.py --threads 1 --out feasibility.json
python -B d12xar_maxmin_tests_v3.py --threads 1 --out margins.json
```

Use fresh output names. Compare with the corresponding sections of
`mixture-evidence.json`. No datasets, weights, network access, optimization
libraries or prior VM-Math imports are needed for these tests.

```python
import d12xar_cone_v2 as C
import d12xar_maxmin_v3 as M

# Path 0 ties both rivals only at equal expert weights. It wins priority.
A = [[0, 0], [1, -1], [-1, 1]]
allow, gold = [0, 1, 2], [0]
ok, checks = C.classify(A, allow, gold)
assert ok
i, gap, proof = M.all_aliases(C.integral(A), gold, allow)
assert gap == 0

# Move the target to path 1. The same zero gap now loses a strict constraint.
B = [A[1], A[0], A[2]]
assert not C.classify(B, allow, [1])[0]
assert M.all_aliases(C.integral(B), [1], allow)[1] == 0

# Neither single expert wins. Mixing the experts beats both rivals.
D = [[0, 0], [-3, 2], [2, -3]]
assert C.classify(D, allow, gold)[0]
assert 2*M.all_aliases(C.integral(D), gold, allow)[1] == 1
```

The portable core expects a rectangular nonempty **list of lists** of finite
Python floats or integers. Pass reusable lists of original path indices;
do not compress or reorder ties. The gold list must contain all and only
eligible aliases of the target class. The game needs at least one opponent.
This is a numeric research helper, not an untrusted-input file reader. Its
internal dict keys are integers; JSON readers must restore integer keys
when reading back saved opponent and blocker maps.

## Why the certificates work

Convert each finite float to its exact binary rational, scaling every entry
by the same positive common denominator (the maximum denominator from
`as_integer_ratio`, a power of two). This does not model subsequent floating
rounding. For target path i and each eligible **non-target** j, let d[j] be
the expert-vector difference target minus opponent. A winning i requires

- d[j]·w > 0 for j < i (the rival wins a tie);
- d[j]·w >= 0 for j > i.

An even higher target alias cannot spoil class success. Conversely, the
actual top target must pass these inequalities. So take the union over
target aliases. **Do not** require one target to beat other target aliases.

### Tie-aware feasibility

Rows may be divided by the positive GCD of their integer entries (leave
zero rows alone). Add a strict row of ones with index −1 to forbid the
all-zero vector. The constraints are homogeneous: divide any nonzero
nonnegative witness by its sum to obtain simplex weights. The dictionary
uses sum w <= 1 and a nonnegative common slack t on all strict rows. Any
positive t suffices. If infeasible, a positive integer combination of at
most (#experts + 1) rows is coordinatewise nonpositive and includes a
strict row. Dotting with any w >= 0 gives an immediate contradiction.
Verify a certificate for **each** target alias before declaring failure.
These arithmetic checks don't require trusting pivot choices. The search
uses a fraction-free simplex dictionary with Bland's pivot order.

### Optimal worst-opponent margin

Use the original differences **without per-row GCD normalization**. For
each target alias maximize min_j d[j]·w over simplex weights. Adding the
same positive shift (1 + largest absolute entry) to every payoff makes the
optimum positive and forces the scale constraint to be tight. Subtract the
shift after solving. A primal strategy w and opponent distribution y prove
optimality when

    min_j d[j]·w = max_k sum_j y[j] d[j,k].

Indeed any mixture's worst payoff cannot exceed its y-average, which
cannot exceed that right-hand maximum. Both integer strategy vectors in
the receipt are normalized by their respective sums. The returned margin
uses the scaled integer matrix: divide it by the common denominator to
restore original score units. Take the largest optimal margin over aliases.
Positive means strict clearance is possible; negative rules out even a
tie; zero requires the separate first-index test. Independent row
normalization would change the margin, so is used for feasibility ONLY.

### Validation

The two tests independently enumerate one-dimensional simplex endpoints,
all score crossings, and (when deciding strict feasibility) open intervals.
The feasibility suite covers all 3-path, 2-expert score arrays in
{−1,0,1} and every nonempty target subset (5,103 cases), plus 1,440
multidimensional cases, tiny floats, first-tie reversal and invalid inputs.
The margin suite enumerates 15,625 three-opponent games over {−2,…,2}
plus 432 integer games up to six dimensions. Early failed prototypes are
not promoted: a singleton negative row was misnormalized by reducing GCD
without an initial value; two initial game checks summed dictionary keys
instead of masses. The released revisions use gcd(*row) and explicit
sums of values. No archived corpus forecast was selected using a failed
version.

## Application to a frozen, repeatedly examined TRAIN cohort

The numerical core above is portable. The following is a recorded run,
**not** a claim that private model states or raw records are shipped.
The codeless aggregate sections are pinned by SHA-256 in the evidence
file; any exact replay of the application needs the same frozen forecasts,
source folds and labels. No official TEST, challenge selection, model fitting
or out-of-sample improvement is involved.

We extracted the three individually standardized original streams
(typed geometry, pair features, and mean neural chart) plus two prior
streams (the signed, already calibrated endpoint and recipe terms).
The coefficients within each prior stream are fixed. Only the five whole
streams are reweighted. The combined score from the original grouping
matched every original selected path; splitting the last dot product and
summing the five columns changed scores by at most 1.78e−15 on this bank.
Neither exact binary-rational equal weighting nor rounded equal weighting
changed an original pointwise path. This is an observation, not a proof
for new inputs.

| Diagnostic | Point: 409 | Conditional: 390 |
|---|---:|---:|
| Original correct | 198 | 159 |
| Strictly positive optimum | 319 | 286 |
| Zero optimum, favorable first-index tie possible | 9 | 10 |
| Zero optimum, first-index tie cannot work | 32 | 45 |
| Negative optimum | 49 | 49 |
| Oracle maximum number attainable | 328 | 296 |
| Impossible even with per-record oracle | 81 | 94 |

Point means original legal-path mask. Conditional means the 390 positive
triples with three distinct values. Hold the masked prompt, scores and
weights fixed. Demand the correct signed partial-integer function
everywhere the reference is defined over that positive-distinct domain.
The wrong-path set is the union of paths simultaneously defined with the
target **somewhere**, using the previously proved 31-domain co-legality
table. This reduction is exact: the best target alias is fixed wherever
the target is defined; if a wrong path outranks it on any common input,
either that wrong path or another wrong path wins. It does not apply to
value-dependent score re-normalization or a nonnegative-output filter.

The difference between strict and tie success matters here. Of the 211
point errors, 121 permit strict correction by oracle weighting, 9 require
a favorable tie, and 81 are impossible. For 49 of the latter every target
alias already has an individual componentwise blocking path. For the rest,
positive combinations provide the obstruction. The field
`one_common_direct` checks whether the first such rival found for each
alias is the same, a sufficient condition only. `some_axis` allows an
oracle to select a single expert separately for every record.

### Why choose a margin rather than the first feasible witness?

The first tie-aware dictionary witness, replaced where possible by a first
strict witness, often sits very close to a boundary. Testing these weights
in the original FP64 assembly gave 281 point / 240 conditional successes.
Maximizing the worst-rival margin instead recovered all 47 / 56 missed
successes at the sampled optimizers. The chosen runtime strategy matched
the *correctness bit* for every problem, not necessarily the winning path:
15 / 14 path indices differed. In the aggregate, the field named
`live_changed_class` counts flips of correctness, **not** different wrong
classes. In this bank no nonzero optimal margin had absolute value at most
1e−10. This is an empirical diagnostic, not a numerical acceptance threshold,
a statement about every optimizer, or an end-to-end accuracy gain.

Only the elementary tests use stand-alone generated scores. Per-item
integer certificates, vocabulary, source records, model states and runtime
logs are excluded from this release.

### Independent replay and next-step gate

A second implementation checked all 799 feasibility decisions, including
771 primal and 577 dual receipts across the ordinary and strict checks.
Searching the intersection of all direct blockers, rather than comparing
just the first blocker for each alias, found a common blocking path in
48 of 81 pointwise and 56 of 94 conditional failures. These observations
apply only to the five-stream scoring rule. They do not exclude new
features, different class aggregation, nonlinear selection or signed
weights.

On 306 inputs where the three base streams disagreed before legality,
63 original errors admitted strict mixtures but no strictly winning
individual stream. However, each expert's masked gap (best minus best
different function) was weak evidence for choosing that expert. Comparing
high to low gap terciles, each of size 102, the pointwise changes were
+5, +14 and +5 correct. Only one of three experts cleared the declared
10 percentage point signal gate. Simple confidence selection achieved
161/409 and plurality with confidence tie break 164/409, vs the original
198/409. **No learned router was trained**. This is evidence against a
specific confidence-based strategy, not an impossibility theorem for
input-dependent calibration.

All 2,412 target-alias margin games were also independently checked by
comparing exact primal and dual payoffs, without importing the solver.

