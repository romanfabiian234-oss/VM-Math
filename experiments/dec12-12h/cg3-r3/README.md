# CG3: when every computed quantity must be used

**Negative comparative result.** On a controlled arithmetic source-binding task, the structured loss improved over unconditioned local training, but a simpler conditional loss almost tied it. The preregistered superiority gate failed in all three seeds. Neither approach was promoted. These are small log-linear models on simulated cues, not language models or a claim about natural math performance.

## What exactly is random?

Inputs are an ordered list of physical numbers, a transcript with all numeric operand/result values, and three synthetic cue fields for each possible prior source at each operand. Equal values do not merge source identities. Earlier registers are numbered after the physical sources. Each operand must name a matching earlier source, and every nonfinal register must be used at least once, so the entire evaluation reaches the final operation. Physical sources may be repeated or unused. No constants. A complete labeled graph is an ordered source vector, not a numerical answer.

Seeded inputs are created *before* drawing any reference labels. Each flat row has all ones and only 1×1=1 operations. A mixed row uses ones and twos, with the previous result value present in the next instruction. This guarantees a connected assignment; it is not supplied as the true attachment. Three random cue variables are drawn independently of any prior label via a uniform code in 0..17 per candidate position. The five reader features are R (register), L (most recent prior register), A,B in {−1,0,1} and C in {0,1}. All three cues have nonzero teacher coefficients; “nuisance” in the lock is informal, not an unused channel.

A **whole graph** is sampled under each of two laws, not one source independently at each operand. Each feasible graph has mass proportional to a product over chosen links of 2^u:

* main: u = −2R − L + 2A + B + C;
* interaction: add 2RA, which the common linear family cannot represent as a general local potential.

Adding 8 to each u gives nonnegative integer exponents without affecting relative weights. A suffix count DP and one uniform integer rank from the exact total unrank the entire graph. Each JSONL record contains [seed,n,m,style,index,x,steps,cues,two samples]; each sample stores [total integer mass, rank, ordered graph]. Inference parses the input prefix, discarding the whole sample field. Raw numbers determine the eligibility mask but are not candidate-score features.

## Protocol and proof

The **frozen** [protocol and dataset receipt](dataset.json) precedes fitting. Per seed (107, 509, 1601), train on 2,048 rows (3/4 physical slots, 2/3 steps; two styles × 256 per shape) and evaluate once on 1,536 withheld rows (5/6 slots, 4/5/6 steps; two styles × 128 per shape). Widths and depths are disjoint, but vocabulary, arithmetic rules and cue law are shared. Repeated flat transcript patterns do not constitute independent natural problem families.

Let b be the bit set of required registers already used. Selecting source j at ordered operand t leaves the same mask for a physical source or adds its register bit. Start at the empty mask; accept only the full mask. The forward messages add products of edge weights over all prefixes reaching each mask. Backward messages sum all suffixes to acceptance. Thus the acceptance mass is Z and
`P(g_t=j) = Σ_b F_t(b) exp(z_tj) B_{t+1}(b ∪ bit(j)) / Z`.
Per-operand max shifts cancel and are restored in log Z. The derivative of log Z is this edge marginal. Replacing sums by maxima and products by additions yields legal MAP. Ordered source index breaks exact computed suffix ties, not all real-arithmetic ties independently of rounding.

For m≤6 there are at most 32 states, even for 6 equal physical ones and 6 multiply instructions with 495,672,372 connected graphs. This is an exact discrete algorithm evaluated in binary64, not a numerical exactness guarantee. The bounded implementation assumes validated inputs; dense transition matrices prioritize transparency, not asymptotically lowest runtime. On 8,870 prior small transcript lists (59,621 enumerated graphs) maximum absolute log Z and marginal differences vs enumeration were 1.78e−15 and 9.99e−16; zero MAP disagreements on integer test scores. The separate training-objective check verifies 96 explicit supports and 60 gradient coordinates, maximum error 1.42e−11.

All arms use the same five features, exact sampled graph labels, zero initialization, 40 full-batch binary64 BFGS updates, step-norm cap 1, and L2 coefficient 10⁻⁴. The NLL (or sum of conditional NLLs) is divided by number of operands per row then averaged. The common deployment decoder always uses the original connected graph distribution without auxiliary offsets or truth restrictions. Objectives:

1. **joint**: exact connected graph likelihood;
2. **local**: independent softmax per operand;
3. **viable**: local on edges occurring in some connected assignment;
4. **offset**: local with the log-uniform-connected edge marginal as a training offset, zero-support edges excluded;
5. **count**: require at least m−1 register selections in total, not every individual register;
6. **conditional**: hold the other true assignments fixed and predict one operand. If removing that choice would orphan a register, its conditional is a singleton with zero loss; otherwise normalize over all value-matched legal origins at that time.

The conditional model uses the other labels *during training only*. This strong control is especially relevant here: the adjacent-successor construction supplies a legal path between any two graphs by one-site changes. It is therefore not a general test of disconnected conditional supports.

## Results

All 36 fits converged (1,440 updates). Inner fit wall summed to 5.856 seconds on one CPU-thread configuration; this is not an inference speed claim. The held result is an equal average of per-row means, then over seeds. Role accuracy is the true-law marginal mass at each first argmax of the fitted marginal. Whole-graph accuracy instead compares connected MAP to the sampled graph. A sampled answer need not follow the most likely assignment.

| Arm | Main KL nats/edge | Main expected role | Main observed exact graph | Interaction expected role |
|---|---:|---:|---:|---:|
|local|0.191704|55.633%|2.409%|58.311%|
|viable|0.122441|58.533%|2.908%|61.778%|
|count|0.062342|59.042%|4.123%|61.741%|
|offset|0.034489|61.912%|4.297%|65.427%|
|conditional|0.001345|63.011%|4.905%|65.966%|
|joint|0.000553|63.052%|5.013%|66.226%|
|known teacher|0|63.072%|4.861%|67.302%|

For each seed, joint had to beat the strongest non-joint fitted comparison per metric by ≥0.01 nat/operand and ≥1 percentage point of expected role on main, and lose ≤1 point under interaction. Conditional was the strongest control. Main KL advantages were 0.001061 / 0.000951 / 0.000364; expected-role advantages were just 0.0676 / 0.0313 / 0.0223 percentage points. Interaction advantages 0.2094 / 0.3007 / 0.2707 points do not rescue the rejection. Both conditional and joint selected a true maximum-mass graph on every main row; a sampled exact match near 5% is not inconsistent with that, nor does it beat the true Bayes rule.

## Post hoc: choosing a feasible action

This comparison reuses frozen forecasts. It changes no fit, gate, or primary evaluation. Expected count of correct links for proposed graph g equals `Σ_t P(G_t=g_t)`; independence is unnecessary. Maximize this sum over legal graphs using the same max-sum DP with marginal probabilities **not log-probabilities** as scores. It is optimal for feasible Hamming actions under the supplied law, not necessarily under the true law. Independent marginal argmax need not be a valid graph. Whole-graph MAP optimizes a different utility.

The greedy comparator reserves one eligible site per mandatory register, newest first, minimizing loss relative to each site's unrestricted marginal maximum. Unreserved sites take their local maxima. For each equal value, eligibility sets are nested chronological suffixes. When processing a register, younger same-value registers have occupied exactly their count of sites in its suffix, and feasibility ensures at least one spare site. Different values do not compete. This guarantee requires unrestricted reuse, full matching lists and no other masks; it does not prove optimality.

| Main joint model action | Legal | Fitted expected role | True expected role | True whole-graph probability |
|---|---:|---:|---:|---:|
|independent|88.021%|63.040%|63.051%|4.223%|
|MAP|100%|62.067%|62.052%|4.791%|
|greedy|100%|62.936%|62.935%|4.299%|
|feasible Hamming|100%|62.962%|62.967%|4.319%|

Known-law feasible Hamming reaches 62.989% expected role. For the interaction teacher, fitted Hamming estimates 64.025% versus a true 66.245%, while greedy gets 66.213% true. Across both laws, all fitted arms and the known-law oracle, greedy is within 10⁻¹¹ fitted utility on 63,475/64,512 decisions: close but not exact.

**Example.** From (1,2,3), compute 1+2=3, then 3×3=9, then 9+3=12. Three positions may use physical 3 or the first register; at least one must use the latter. For weights register:physical 1:9, each register marginal equals 100/271, so the independent vector is illegal. For 2:3, the marginal is 25/49: feasible Hamming uses all three register links, MAP exactly one. Neither is evidence of an underlying human intent.

## Reproduction and interpretation

Fresh CPython 3.12.16, NumPy 2.5.5 (the deterministic integer data generator itself is standard library only). Run with assertions enabled, one BLAS thread. No external datasets or private weights. The [data lock](dataset.json) fixes rules, seeds, split, masks, code SHA and expected byte digests. No labels are needed to regenerate records. The original run checked both files line by line through EOF against a second generation, then an independent weighted inclusion-exclusion/rank-interval procedure confirmed every byte and all 21,504 draws before fitting.

| Synthetic file | Rows | Bytes | SHA-256 |
|---|---:|---:|---|
| data.train.jsonl | 6,144 | 1,150,296 | `2c2c6989825911d400ef78cd4147a837a03e7c77c750be03784e27f6c512455b` |
| data.held.jsonl | 4,608 | 1,699,300 | `32f45638fe3a2b080f0928210331c6dc2707dad0d13da1a6c86ba16f6bdc8787` |

```sh
set -eu
sha256sum -c SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
d=$(mktemp -d)
cp d12xa3_*.py "$d/"
cd "$d"
python3 -B d12xa3_cgdata.py --threads 1 --out data.json
sha256sum data.*jsonl
python3 -B d12xa3_cgmodel.py --threads 1 --train data.train.jsonl --out checks.json
python3 -B d12xa3_cgfit.py --threads 1 --train data.train.jsonl --out fit.json
python3 -B d12xa3_cgpred.py --threads 1 --held data.held.jsonl --state-file fit.states.json \
  --expected 6d6c23079ae025ad958751736ad3f4d25782d649112bb7524c0234a0b331fec4 --out forecast.json
python3 -B d12xa3_cgscore.py --threads 1 --held data.held.jsonl --state-file fit.states.json --archive forecast.npz --out score.json
python3 -B d12xa3_hamming.py --threads 1 --held data.held.jsonl --archive forecast.npz --out actions.json
sha256sum score.json actions.json
```

A refit is **not** a guaranteed cross-platform reconstruction of the original FP64 state. Rounding, BLAS, CPU differences and compression can change bytes. Only identical hashes are accepted by these strict replay entrypoints. If a state or archive hash differs, stop and record a distinct refit, not a replay of the sealed predictions. Original archives and wall-time logs are not distributed. The compact [summary](summary.json) is a projection of the verified run. It includes all seed/arm means and gates, not per-record data.

The optional `d12xa3_partition.py` standalone validation (not needed to generate CG3) takes `--labeled material.labeled.jsonl --threads 1 --out partition.json` using the separate [small polynomial family's exact byte recipe](../provenance-policy-r3/README.md) at commit `6530a7604d36d160be5ebdc7c4b11af578158f44`.

Checksums of original verification artifacts:

* Input-only 1,080-array archive: `16865d24e251e864f1bef4d7181eb643b14bb83fdfc5cd28659246315469cc39`.
* Primary score: `2b51ad52a80e1a67bcf3cd312743d7f62d3b872e2215b947fb40671623e9ee52`; post hoc actions: `ac0f58cc817a46fc264c30fb51d409098c69520658b507c59d5701ec18a9d8e8`.
* Independent audit receipts: exact data `243e6bac760f3df7a9f006230158e15317228fd8bde700fa95393f488aeb3d08`; DP `23ba89f3ae1436d332791bb8469d3b2933ce9267d2cc11eff60d773bea24920c`; objectives `d4ef0966add8ce8322ede7f5a22f4f5f3e10698a655e085eff6413019b2b18bf`; 36 frozen states, all 1,080 arrays and primary rejection `0c24c2466e4b34080f6cec1e9b40b3f443b5a803c0afc53f986d74181da13b1f`. Independent objective audit v1 failed on a reference summation tolerance; v2 used integer counts divided once, without changing models, input or gate.

Independent weighted-assignment validation for the post hoc Hamming objective (receipt `a6d7b0daa4a3e6b93ea58c974b255946b55217d870aee77a989189161aad1e72`) recovered all 1,037 strictly suboptimal greedy cases out of 64,512. Maximum fitted sum-of-marginals discrepancy vs DP was 5.33×10⁻¹⁵. This verifies optimal utility numerically, not identical chosen assignments under ties.
