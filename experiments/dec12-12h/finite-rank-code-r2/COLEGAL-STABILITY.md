# What survives a change in the numbers?

This is a certificate for a **fixed path ranking**, not a new text solver.
Given three distinct positive integer values (1–999999), the typed API
determines whether the first legal maximum will choose the same signed
partial integer function whenever the reference remains defined.
Intermediate and final results can be negative; divisions must be exact.
A witness can be algebraically valid without making sense in a story.

## Reproduce from this directory

Keep the adjacent d12xar_orbit_code.py and d12xar_math/ source layout.
The following commands need Python 3.12, no ML dependencies or dataset.
Run with assertions enabled; use a fresh output directory.

```sh
d=$(mktemp -d)
python -B d12xar_colegal_proof.py --threads 1 --out "$d/d12xar-colegal-proof.json"
python -B d12xsr_colegal_independent.py --threads 1 --out "$d/replay.json"
python -B d12xar_colegal_static.py --threads 1 --out "$d/static.json"
python -B d12xar_colegal_priority.py --threads 1 --out "$d/priority.json"
```

The generated proof archive SHA-256 is
`75c2e7c01e348c4a606cd17df19f1e265c06f73a48b901869346c0b53c6c702e`.
The independent checker reconstructs domain atoms and necessary
inequalities and validates every certificate, not just the digest.

```python
from d12xar_colegal_static import PLANS, certify
z = [0]*144
z[PLANS.index((0,1,2,0,0))] = 1  # (a+b)+c
z[PLANS.index((0,1,2,3,0))] = 2  # (a/b)+c
assert certify((2,1,3),z)["stable"]      # only on this winner's domain
assert not certify((1,2,3),z)["stable"]  # sum loses at (2,1,3)
```

### Why finite certificates suffice

144 programs define 80 signed partial maps and 31 execution domains.
For each unordered domain pair (including identical domains), either
a concrete common legal triple exists (433 pairs, maximum witness 18)
or the pair is impossible in every strict ordering of the three inputs
(63 pairs × 6 exact contradictions). A finite grid *only finds witnesses*.
Infeasibility follows from nonnegative combinations of necessary linear
inequalities giving zero coefficients and positive right-hand side.
For instance, a positive proper multiple of a distinct positive integer
is at least twice it. The relaxation does NOT infer that a divisor of a
product must divide one factor: 6 divides 2×3 but neither 2 nor 3.
Distinctness and positivity are essential assumptions.

Consider the highest-ranked path whose domain intersects the reference's.
It wins at their common witness: any better path legal there would itself
have an intersecting domain. If it denotes the reference, it is legal
wherever the reference is, and beats every possible competing class.
First occurrence breaks ties. This argument does not transfer to
legality-dependent probability pooling, additional sign filters, changed
text features, hidden constants or other arities.

### Existing chart diagnostic, not a promotion

The optional command below also needs the adjacent chart/reader modules,
CPU PyTorch 2.8.0 and the public upstream GSM8K TRAIN JSONL
(SHA-256 17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465).
Set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1.
No source items, models, raw forecasts or held data are distributed.

```sh
python -B d12xar_colegal_chart.py --train "$TRAIN" --out "$d/chart.json"
# Optional second command regenerates scores and tests numerical stability:
python -B d12xar_colegal_final.py --train "$TRAIN" --out "$d/numeric.json"
```

Of 409 reused developer examples, 390 have the required three positive
distinct values. The primary fixed-score chart selected the reference
function on 179/390 original inputs, but only 156 are guaranteed over
the reference-defined domain; 155 even rank the correct function first
without legality. The 23 fragile cases include 22 explicit numerical
errors. On the remaining one, the only two paths above the best reference
alias are reciprocals of the reference: if both positive reciprocal
values are integers, both are 1. Thus a changed function need not mean a
numerical error on that overlap. This distinction is *not* a rule to merge
reciprocal programs.

The masked chart uses the same tokens and arities across substitutions;
a replacement triple check also confirmed bit-identical scores. This does
not test raw-text normalization. The chart internals use assertions; use
the typed standalone entry point for validated inputs. No official TEST,
new training objective, broad language claim or production policy change.

### Numerical answer certificate (separate metric)

For all 3,160 unordered pairs of distinct full-function classes:
174 have no common domain, 2,938 have legal unequal witnesses, and 48
give the same number whenever both are legal. The 48 include 24 identical
rational maps with different domains, 18 exact reciprocals (integer
reciprocals must be both +1 or both −1), and six sum/difference pairs.
For the last family, c/(a+b) exact forces c≥a+b, while b/(c−a) exact
then forces b≥c−a. Both must return 1. These are proofs of agreement on
the overlap only.

Pairwise threats need not win in a complete ranking. For example, take
reference c/(b/a) and the higher ranked paths (c/b)×a, c/(a×b), (a×c)/b
in that order. Whenever the middle threat is defined, the first path
is also legal (a×b dividing c implies b divides c). The first and last
paths agree with the reference wherever both are legal, and the last is
always defined when the reference is. Removing the first path makes
(2,4,8) a counterexample: 1 instead of 4. This control is executable.

On the frozen 390, the numerical procedure proved 156 full-function
stable plus three numerically stable only. 231 have actual wrong-number
witnesses, zero undecided. The function criterion remains 156.
Arbitrary new priority orders may yield unknown: lack of a discovered
numerical witness is not a proof. No gains are attributed to this metric.
