# MA3 | Exact additive action by representative matching

An opt-in bounded **decision** algorithm, not a trained predictor, posterior summation, lexer or change to any default. Same numbers do not imply the same source or event. The constraints below encode a mathematical contract, not evidence that an attachment is linguistically correct.

## Domain and objective

`action(x,steps,z,certificate=False)` accepts plain Python tuples only. Physical x has n=3…6 plain integer values 0…999999. There are m=1…16 chronological observed quadruples (a,opcode,b,result), entries nonnegative plain ints below 2^128. Opcodes 0,1,2,3 mean a+b, a−b, a×b, exact a/b (nonzero denominator). A negative stage is not an admissible observation. The E=2m **ordered** operand sites use physical IDs 0…n−1 or already written result IDs n+i of the same displayed value. Reuse, unused physical slots and equal-valued slots are allowed. Every R=m−1 preterminal register must appear at least once. Since references are chronological, this means every stage reaches the last result. No distinct-source, unit, unstated-constant or stock rules are inferred.

z is an E×S tuple of tuples of plain finite Python binary64 floats, S=n+m−1. Negative utilities and signed zero are allowed. Reject missing, nonfinite, mistyped and malformed input (even in masked cells), arithmetic errors, absent origins or no connected solution with ValueError. Choose the lexicographically smallest complete ordered ID tuple among maximizers of the exact real sum of supplied utilities. Only the decision is returned, or (decision,(assigned_sites,u,v)) with a certificate request. This is not the rounded sum recurrence of an FP64 decoder.

## Why it works

For every eligible utility write z=a/d exactly as a dyadic. Q=max d is a common denominator, at most 2^1074. Set B=2^ceil(log₂ S). Replace utility at zero-based (t,j) with

    (a·(Q/d))·B^E + (S−1−j)·B^(E−1−t).

Exactly one digit per position is selected. The complete suffix lies between 0 and B^E−1, so it cannot outweigh even one lattice unit of score. Maximizing the suffix breaks true ties in ascending ID order. Reduction modulo B^E recovers the digits even for a negative total. Unbounded integer arithmetic matters: the largest encoded edge had 212 bits in this benchmark and 2,106 in the subnormal/extreme regression.

Let each position start with its best eligible edge. For each required register and site, its nonnegative cost is the regret of forcing that register at that site. A forbidden edge costs one plus the sum of all allowed regrets. Any feasible graph has a distinct representative site for every mandatory ID. The other sites can be replaced by their local winners without losing coverage or decreasing utility. Conversely any all-allowed injective matching of registers into sites completed by these winners is legal. Therefore a minimum-cost rectangular assignment suffices. A total reaching the forbidden sentinel proves infeasibility. Different choices of representatives may encode the same graph; **do not** count matchings as distinct graphs or as posterior mass.

Hungarian shortest augmentations use O(E R²) arithmetic plus O(E S) setup, not constant-cost bit operations. Storage is O(E S + ER). The exact dual has u_i+v_t ≤ cost_it, v_t≤0. A matching achieving sum(u)+sum(v) certifies optimality. `d12xa3_mverify.py` reconstructs scores via Fraction and checks the actual returned graph, legality, dual tightness and unused-site conditions.

## One frozen benchmark, no deployment

Synthetic n=6. Depth × layout (flat ones / mixed with two of each value 1,2,3) × utility family (grid / continuous) × 32. Every adjacent result is demanded in the next marker though source identity may be ambiguous. Grid draws randint(−24,24)/16; continuous uses a signed offset on a 53-bit integer lattice, not a continuous mathematical law. Input creation, parsing from disk and imports are outside the clock. Each call includes validation, mask/cost construction, solution and output conversion from typed tuples. For each 32-case cell record first-call time with the NumPy destination cache cleared (one row, except batch32); not a process cold start. Then rotate starts over five warm trials; summarize the median total for each cell. All nanoseconds, including first calls, are in [timing.json](timing.json).

| m | exact matching | exact integer mask DP | FP64 DP single | FP64 DP batch32 | float matching, different tie rule |
|---:|---:|---:|---:|---:|---:|
|2|29.20|21.94|82.46|18.86|13.47|
|3|41.40|32.55|106.52|28.72|19.76|
|4|63.38|48.32|137.90|43.92|29.94|
|5|76.87|66.73|168.26|49.39|38.41|
|6|101.12|91.68|202.86|75.69|49.24|
|8|140.51|186.53|—|—|80.05|
|10|199.00|615.77|—|—|118.47|
|12|259.33|—|—|—|152.14|
|16|414.03|—|—|—|257.32|

Entries are microseconds/record, each the sum of four median cell times divided by 128. At m=2…6 the 640-case total of medians was **39.93 ms matching vs 33.44 ms exact mask** (matching lost 19 of 20 cells). The FP64 vectorized comparator took 89.34 ms single but 27.72 ms batch32 total. At m=8 and 10 matching beat the exact mask aggregate; no claim about a universal crossover, other CPUs or unmeasured m=12/16 DP. The faster float matching (19.31 ms small total) had 79 different decisions in 1,152, all true ties, and cannot stand in for exact lex order. Its sentinel relies on this benchmark's bounded scores.

Checks: 1,152 certificates, 896 exact DP agreements, 640 observed FP64 DP agreements per batch strategy, 8,870 prior small transcripts/59,621 enumerated graphs (221 tied optima), 14 malformed cases per exact method. A separate explicit 2^−54 advantage followed by +1 rounds away in the FP64 recursion: its first ID is 0, exact is 1. Therefore observed parity is **not** universal. No training, transfer, language or application wall-time result.

## Reproduction

CPython 3.12.16, NumPy 2.5.5, CPU, assertions enabled. No private inputs. The standard-library recipe in [dataset.json](dataset.json) and [d12xa3_mdata.py](d12xa3_mdata.py) fixes the order, masks and the separate seed MA3/m/layout/kind/index. A second generation verified every line through EOF before the audit and the single timing campaign. There is no train split. Exact input: 1,152 records / 6,055,184 bytes, SHA-256 `213f88313ccb9601edca823ecb5c95e673019b6e8a8dc2190f951c04859eb51d`. Separate small synthetic input digest `f3485d570f282f3d7afe0062ffc3d3a929ef38abd849ee3a3f91ef85f562fc57` comes from [provenance-policy-r3](../provenance-policy-r3/README.md), commit 6530a7604d36d160be5ebdc7c4b11af578158f44. FP64 comparator from [cg3-r3](../cg3-r3/README.md), commit 4fe7c1b428b8b603d83ad3583037adc75797a0af.

```sh
set -eu
sha256sum -c SHA256SUMS
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
d=$(mktemp -d)
mkdir "$d/d12xa3_public"
cp ../attachment-identifiability-r2/d12xar_attachment_core.py "$d/d12xa3_public/"
cp ../provenance-policy-r3/d12xa3_policy.py ../provenance-policy-r3/d12xa3_family.py ../provenance-policy-r3/d12xa3_material.py ../cg3-r3/d12xa3_partition.py "$d/"
cp d12xa3_*.py "$d/"
cp dataset.json verification.json "$d/"
cd "$d"
python3 -B d12xa3_material.py --out material.json --threads 1
python3 -B d12xa3_mdata.py --out data.json --threads 1
cmp dataset.json data.json
python3 -B d12xa3_mverify.py --input data.jsonl --small material.labeled.jsonl --out proof.json --threads 1
cmp verification.json proof.json
python3 -B d12xa3_mtime.py --input data.jsonl --out measured.json --threads 1
```

Timing measurements vary. Compare the parity and roundoff witness separately; the frozen [verification receipt](verification.json) is deterministic in the stated environment.
