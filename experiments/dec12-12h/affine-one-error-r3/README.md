# RX1 | Count latent role states with at most one wrong numeric answer

**An observation-specific check, not a global code guarantee.** Given for each observation two known candidate slots, a center shift, ordered offsets and a signed or absolute response, count how many sign vectors disagree with exactly zero or one nonmissing logical answers. This can decide a particular instance even when no uniform distance promise holds. It does not recover a natural-language reading, assess probabilities, authenticate sources or justify a corruption budget.

## Contract

`solve(n, rows, method="rollback")` accepts 2…8192 vertices and at most 16,384 plain tuple records, in a tuple. Every row is

    (i, j, u, v, A, directed, y)

with distinct endpoint IDs 0≤i,j<n, nonnegative offsets u,v<2^32, |A|<2^32, a plain boolean, and integer |y|<2^64 or None for an erasure. Plain integer types only. Order matters. Duplicate unordered endpoint pairs including reversals are refused. The caller must still establish that these are distinct logical measurements and that the same calibrated sign context applies. Copying one erroneous measurement under other IDs violates this model. No repeated accesses or graders are assumed independent.

Each unknown s_i is −1 or +1. The computed answer is A+s_i u−s_j v when directed and its absolute value otherwise. Offsets and center differences are per-edge. A wrong answer counts once even if it normally pins **both** signs. Erasures impose no constraint and do not consume the one-substitution allowance. Zero is a real response.

For a supported row set, the result contains `zero`, `one` and `total` counts, `observed` M, `candidate_count`, `deletion_sum`, and status `inconsistent`, `unique` or `ambiguous` according to total. Only a unique result carries a witness. This guarantees uniqueness **within** the budget, never that the generating world met that budget. A true generator with two errors can collapse onto another valid vector. See the [centered counterexample](../directed-evidence-r3/README.md) and [unequal-center boundary](../shifted-evidence-r3/README.md).

### Truth tables before solving

Evaluate all four endpoint sign pairs for each observed row. Empty support is a contradiction, not malformed input; one pair is two absolute pins; two pairs form a binary XOR relation or one pin; four pairs impose nothing. These are affine over binary signs. No assumption that zero or equal offsets behave like unequal positive offsets is needed.

A three-cell support is **not affine**. For example |1+s_i−s_j|=1 admits all except (+,−). Any such row returns only `{"status":"nonaffine"}`, even if deleting it might solve the rest. Do not read this as inconsistent or as zero possible worlds. Unsupported types or out-of-domain inputs raise ValueError.

```python
from d12xa3_rx import solve
r = solve(2, ((0,1,3,1,0,True,2),))
assert (r["zero"], r["one"], r["total"]) == (1,3,4)
assert solve(2, ((0,1,1,1,1,False,1),)) == {"status":"nonaffine"}
```

## Exact algorithm

1. Use a parity disjoint-set union (DSU) over n bits plus a fixed zero anchor for unary pins. An independent equation merges two components. After r successful merges, a consistent set has 2^(n−r) sign vectors. One conflicting equation empties it. No rank or value is inferred from observed numerical agreement alone.
2. Let A₀ be the number satisfying all M answers, and B_i the number after deleting **both pins together** or the full other relation of logical answer i. Every clean world contributes M times to ΣB_i. Every world with one error contributes once, and no other world contributes. Therefore exactly one = ΣB_i−M A₀ and at most one = ΣB_i−(M−1)A₀. M=0 gives 2^n clean, zero one-error states, empty deletion sum. Deletion events are not distinct worlds.
3. Scan in order, retaining the logical ID of each row that increases rank and of the first contradiction, then stop. If all consistent, omitted rows follow from the retained basis, so deleting any one omitted row leaves the same count. If inconsistent, the retained subset alone is already unsatisfiable. This includes the entire contradictory row even if its first pin successfully merged. There are at most n+1 candidates. Every other observed row, including every later contradiction or duplicate equation on other legal IDs, is **retained as a constraint when a candidate is omitted**. Noncandidate deletions each contribute A₀. Hence exactly one is simply the sum of B_i−A₀ over candidates.
4. Compile shared noncandidate equations once. If these already contradict one another there is no in-budget world; if they fix every sign, test that sole state. Otherwise on a candidate interval add its right half and recurse left, roll back, then symmetrically add its left half and recurse right. At a leaf only the nominated answer is absent. Conflicting branches contribute zero B_i. Union by size without path compression allows exact stack rollback. Capture at most one candidate witness and expose it only if total=1.

With C candidates, this uses O(M+C log(C+1)) groups of at most two parity equations, plus at most one complete witness retrieval, instead of O(M+C²) groups for the strong rebuild comparator. Finds cost O(log(n+1)) worst case; rollback of a successful merge is constant work. Large integer counts are not unit-cost: up to n+1 significant bits per B_i and an extra O(log(M+1)) bits for their sum. The reference rebuild also shares all noncandidate rows, early rejection, full-rank shortcut and a growing prefix. It recomputes only the suffix after each proposed omission. Neither method consists of M separate all-row solves.

## Results of the locked comparison

Both methods agreed on all 624 typed inputs. Direct arithmetic and exhaustive state/deletion checks applied to all 480 small controls and 36 n=8 timing inputs, with the three-cell refusal checked before enumeration of admissible outcomes. Controls: 304 ambiguous, 138 inconsistent, 12 unique and 26 nonaffine. Timed inputs: 77 ambiguous, 24 inconsistent, 43 unique. Distinct statuses are intentional; none measures accuracy on prose. Additional tests included 13 malformed inputs, a contradiction after one new pin, empty M at n=8192, zero and equal coefficients.

Single CPU process, CPython 3.12.16. From already parsed typed tuples through validation, truth tables, all counts and any unique witness. Imports, file reads and JSON parsing excluded. For each cell, one warm pass per method and five paired rotated trials, 12 records in a cell. Entries in ms are medians for each cell; totals sum the three cell medians. Speed ratios use unrounded times.

| n | Layout | Shared-prefix rebuild | Rollback | Rebuild / rollback |
|---:|---|---:|---:|---:|
| 8 | chain | 0.392 | 0.293 | 1.34 |
| 8 | cycle | 0.354 | 0.463 | 0.76 |
| 8 | mixed | 0.489 | 0.501 | 0.98 |
| 8 | total | 1.235 | 1.257 | 0.98 |
| 32 | chain | 2.327 | 1.521 | 1.53 |
| 32 | cycle | 2.765 | 1.752 | 1.58 |
| 32 | mixed | 2.693 | 1.913 | 1.41 |
| 32 | total | 7.785 | 5.186 | 1.50 |
| 128 | chain | 29.910 | 6.593 | 4.54 |
| 128 | cycle | 30.205 | 6.413 | 4.71 |
| 128 | mixed | 24.190 | 8.360 | 2.89 |
| 128 | total | 84.304 | 21.366 | 3.95 |
| 512 | chain | 483.942 | 35.962 | 13.46 |
| 512 | cycle | 518.363 | 35.483 | 14.61 |
| 512 | mixed | 394.104 | 40.780 | 9.66 |
| 512 | total | 1396.409 | 112.226 | 12.44 |

The predeclared diagnostic required exact parity and ≥2× aggregate at **both** n=128 and 512; this run passes. At n=8 it loses in aggregate. This is not a universal crossover, a comparison with every possible solver, or end-to-end model performance. The [raw timing receipt](timing.json) retains the slower cells. No defaults change.

## Same-byte generation and verification

CPython 3.12.16, standard library, assertions enabled. Synthetic RX1 generator, seeded by the exact strings in source. No external data, train split, refitting or held interpretation. Six deterministic channel variants × two seeds per size/layout. The sparse chain and cycle use centered responses; mixed adds distance-two chords and known shifts. Channel titles refer to the construction, not guaranteed uniqueness or an admissibility oracle. Every input stream was regenerated through EOF before the CPU trial.

| Stream | Rows | Bytes | SHA-256 |
|---|---:|---:|---|
| Controls |480|57,873|`92198f0a1f9d6c9e98e3fe672df286b4d62763230bc8e9a09e4fd57e2f2bc167`|
| Timed |144|841,442|`b7fd26a3fa034d5cb6f4622ff22446b44f0eca19d17919bf3e63150e397ae690`|

```sh
set -eu
sha256sum -c SHA256SUMS
d=$(mktemp -d)
cp d12xa3_*.py dataset.json verification.json "$d/"
cd "$d"
python3 -B d12xa3_rxdata.py --out data.json --threads 1
cmp dataset.json data.json
sha256sum data.controls.jsonl data.timing.jsonl
python3 -B d12xa3_rxproof.py --out proof.json --controls data.controls.jsonl --timing data.timing.jsonl --threads 1
cmp verification.json proof.json
# Optional fresh wall measurement; times and speed gates are machine-dependent.
python3 -B d12xa3_rxtime.py --out fresh.json --timing data.timing.jsonl --proof proof.json --threads 1
```

Reference result-stream SHA-256 `56017d95d181733e9aa2816671e0baeebbfd333ed980aaec03646bbae8ef5b55`. The timed script checks the full verification receipt before measurement; wall times themselves are not byte-stable.

Independent exact verification: data and direct brute receipt SHA-256 `995d7f5461a44d2ae67201a529cd9d7386712c40e720ab8c095d32fe7af17ae2`; all 516 small cases, nine extra controls and 108 larger instances against unrestricted Gaussian-elimination deletions, SHA-256 `7d04238034749d625d355a63e975db719f5c235324827a0f61aee118cfe2b480`. The separate reference did not repeat the benchmark.
