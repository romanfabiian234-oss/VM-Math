# Mix7: terminal supervision learns table entries and which live cells to reduce

**Quality passed; the optional speed gate failed.** With no intermediate targets and no token-to-route labels, a relative-position learner recovered all six policies and 294 observed primitive transitions in all three symbol relabelings. It answered every formal primary input and both members of every route-switch pair. An endpoint-only learner, supplied routing, and deterministic context identification also scored perfectly. This is evidence of joint finite-rule recovery in the declared family, not a reason to prefer all-pairs scoring, a natural-language benchmark or a claim about unrestricted algorithms.

## Reproduce

Run from this directory with its sibling `stack7-r2/` present. The reused Stack7 files are `d12xar_stack_data.py` (arities, shapes and fingerprints) and `d12xar_stack_model.py` (attention control). Original file SHA-256s and the measured CPU runtime are in `summary.json`.

```sh
export PYTHONPATH="../stack7-r2:${PYTHONPATH:-}"
python3 -B -m unittest -v test_d12xar_mix_compile
python3 -B d12xar_mix_replay.py
# Optional: 21 new CPU fits, with PyTorch and NumPy
python3 -B d12xar_mix_replay.py --fit
```

The first two commands use the standard library only. The second regenerates all split hashes, identifies rules from terminal labels and rechecks the exact comparator. The last is a fresh fit, not a promise of byte identity. The portable model-loading path reproduced all 192 complete metric dictionaries (3 seeds × 8 methods × 8 panels), gates and hard digests from the original experiment before release. This package includes no original weights or predictions. Independent scoring separately verified all 21 state and training-fixture hashes, 168 full learned forecast arrays (864,066 log probabilities) and 24 exact comparator arrays. Independent data checks covered 30,240 training and 16,752 panel labels. See the two independent receipt hashes in the summary.

## Grammar and identifiability

Leaves and outputs share seven opaque IDs. Six operator symbols are a random permutation of {addition, subtraction, multiplication modulo 7} × {L,F}; the field is randomly relabeled too. Arity is given. At live width w, an operator chooses positions i < j, older on the left. It removes those two entries, keeps the rest in order, and appends one result. L takes the latest pair and F takes the first pair. Both conventions coincide at w=2; such a step does not diagnose routing. The third candidate extreme X selects the two ends. The primary model uses an unnormalized relative score

    score(i,j) = a_op (i+j−w+1) + b_op (j−i−1).

It places softmax weight over **all** ordered-by-age pairs. A unique hard maximum is necessarily at L, F or X. This is a deliberately limited policy family, not learning arbitrary indexing. Leaf distributions are one-hot. The model computes the new symbol distribution by weighting each pair's outer product then applying the learned table. Survivors also move by weighted sums. Only per-position marginals are retained. This is not an exact Bayesian posterior over possible rewired memories.

Each seed trains on 10,080 distinct words balanced by length (2/3/4 operations) and answer. The neural objectives use the last symbol only. Pairs of translation contexts are interspersed, not linked for the neural learners. In a left comb every reduction has width 2. Paired terminal labels σ(r), σ(σ(r)) identify the bijection σ on all seven IDs; inversion uncovers each hidden cell r. Then existing width-3 followed by width-2 examples distinguish L/F/X by the terminal result for each operator. The only zero-error assignment is the true one on all six symbols for each seed (4,635 route probes across seeds). This proves identification within the specified same-carrier deterministic model, not uniqueness of internal states of other networks. The deterministic control is given the pairing convention and policy family.

Joint 3/4 omit training arity patterns and require distinct leaves versus training repeats. Here an arity pattern denotes a push/reduce word, not necessarily the final execution tree. Deep 6/10 each reach width >5, exceeding all training widths. Each primary arity pattern is balanced by output. Different arities do not guarantee new functions modulo algebraic symmetries. Paired switches replace the first highest-width token by the same arithmetic operation with opposite routing and require the reference output to change. Thus they are outcome-conditioned tests of route use, not natural change frequencies. Neutral swaps occur on the final width-2 operation, where the reference output must agree.

## Results

| Method | Joint / 4,704 | Deep / 4,704 | Changed pairs both correct / 3,024 | Neutral pairs both correct / 648 |
|---|---:|---:|---:|---:|
| Relative, per token | 4704 | 4704 | 3024 | 648 |
| First two (FIFO) | 2803 | 1008 | 3 | 430 |
| Latest two (LIFO) | 2742 | 924 | 3 | 431 |
| Relative, shared | 2232 | 873 | 0 | 386 |
| Binary learned endpoints | 4704 | 4704 | 3024 | 648 |
| Supplied endpoints | 4704 | 4704 | 3024 | 648 |
| Attention 32 | 865 | 737 | 7 | 71 |
| Exact paired induction | 4704 | 4704 | 3024 | 648 |

The relative model also got 3,038/3,038 deep cases in which **both** fixed wirings with true arithmetic disagree with the intended answer. All predeclared quality checks passed for each seed. These counts are correlated synthetic views; there is no independence or broad-language inference.

All models used 24 epochs, 2,160 updates and 1,693,440 input tokens per run, the same schedules, batch 112, one CPU thread, deterministic float32, AdamW without weight decay and gradient norm cap 1. The 2,070-parameter relative model ties the 2,064-parameter binary learner in quality but misses the preregistered ≤2× warm cost gate on every seed: 0.1433/0.0528, 0.1336/0.0563 and 0.1238/0.0543 seconds. Those are medians of five full 3,136-word primary passes including packing, after loading, excluding archive creation. Fit-time and parameter gates passed. Binary scores only endpoints, while relative materializes all pairs including soft survival matrices. Exact induction was faster still when pairing is granted. Exact measured fit and pass times and gates are retained in the summary. No speed win, no change to the default model.

## Two distinct guarantees

**Hard compiler.** Set d=a for L, d=−a for F. For any rival pair, let p=w−1−j for L, p=i for F, and q=j−i−1 for either. The target-minus-rival gap is

    2 d p + (d−b) q.

Here p,q are nonnegative integers with p+q≤w−2. The target is (0,0); both (1,0) and (0,1) occur for every w≥3. Thus the target uniquely wins at every such width iff d>max(0,b). Exact comparisons of stored binary coefficients verified this for 18/18 operator instances. No feature rescaling by width is present. Every table row has a strict maximum equal to the independently identified primitive. The compiler stores the discrete result in 300 bytes (294 cells and 6 routes), excluding interpreter and packaging. Induct on the stream: a leaf preserves the intended ordered list by appending itself; a reduction chooses the proven pair, keeps the same survivors in order, and appends the verified answer. Therefore the **hard** program preserves the list at every prefix of any valid word, subject to resources and the declared conventions.

**Ideal soft bounds.** With positive gaps, extend the normalized relative weights over the triangle to the full nonnegative lattice. The resulting geometric series bounds the total normalizer above by 1/[(1−exp(−2d))(1−exp(−(d−b)))]. Wrong-route mass is bounded by one minus that denominator product, maximized over tokens. Wrong-transition mass when both selected input IDs are correct is at most 6 exp(−m), with m the minimum table logit gap. For exact rational upper bounds, replace exp(−z) by the reciprocal of the positive degree-24 Taylor partial sum of exp(z).

Measure error as the sum of wrong-symbol masses at the intended live positions. With the right pair selected, the two marginal errors are replaced by at most their sum plus transition error; the other positions are copied. Wrong selection can cost at most w−1 units over all surviving positions. A leaf adds no error. In a word with n reductions, just before reduction t (1-based), w−1≤n+1−t. Hence terminal wrong mass is at most n ε_table + n(n+1) ε_route / 2. The bound is below 1/2 through **406, 433 and 323 reductions**, respectively, for the three relative learners under **ideal real arithmetic**. This is not a guarantee on floating-point softmax, underflow, memory availability or unrestricted inputs. Only the checked discrete compiler has the unbounded-length induction statement.
