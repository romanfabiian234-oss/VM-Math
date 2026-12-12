# Three-slot singleton chart fusion (opt-in research prototype)

This is a transformation of the arithmetic chart **scores**, not a new
reader. It was tested on the small detached three-head research ensemble.
It does not change an application default and does not establish a quality
gain, general speedup or exact floating-point equivalence.

## Portable check

Use Python 3.12 with NumPy and CPU PyTorch (observed 2.5.5, 2.8.0+cpu):

    python -B -m unittest -v test_d12xar_fused_three.py

The five tests create deterministic synthetic states, compare against a
separate direct PyTorch formulation, exercise first-legal ties and adjacent
thresholds, and demonstrate why the simplification is wrong for n=4.
No dataset, trained parameters, corpus vocabulary, or custom extension
is required. These checks **do not** reproduce the archived timing study.

## Contract

FusedThree(nets, maps) takes exactly three trusted, immutable evaluation
models of the replicated architecture and the fixed physical 3-slot chart
incidence, as built in the tests. LayerNorm acts on each edge of each
model separately; the three nonlinear activations are not averaged before
GELU. Directed link order: 01, 02, 12, 10, 20, 21. CPU float32, batch 1,
no gradients, document [1,38], nodes [1,3,57], links [1,6,43] and typed
flags [1,144,32]. The expected 144 paths are the six ordered permutations
of the three distinct input indices crossed with four first and six final
operator/orientation codes. This is **not** a general loader or architecture
validator: input order, finite numeric ranges, parameters and layout are
caller obligations. Recompile on any change to parameters or layout.

A path in this catalogue uses each unordered input pair exactly once.
For each pair, subtracting the operation and binary directness
log-normalizers adds the same constant to every path. The ensemble can
drop these constants before per-query standardization, but not if paths
select different subsets of pairs. Linear projection and aggregation can
also be combined in real arithmetic; here accumulation is float64 rather
than the original float32, so differences remain after centering.

1. Call centered_input and apply (z - mean(z)) / max(std(z), 1e-9)
   with population std. This is centered **input**, not absolute logits.
   A query-constant vector is a numerically sensitive special case.
2. Mix with other properly standardized channels and the unchanged prior.
   Compute the original signed-integer legal mask in the identical layout.
3. Call guarded_first(score, legal, reference). It returns (index, used_reference).
   The callback must recompute the **original entire score** for this exact
   context. The empirical <=1e-4 legal top-two margin trigger includes ties;
   invalid or all-false masks are not scored. With an independent bound
   max|new-old| <= e, a new margin > 2e suffices for top-one parity;
   no such a priori global bound is claimed for this implementation.
   Use the original path whenever exactness is compulsory or the domain is
   unsupported. The benchmark interface returns only top path and answer;
   never rely on the fused vector for an ordered list, absolute likelihood,
   training, confidence or original score recovery.

## Archived measurement, separate from the portable tests

timing.json is a sanitized numerical receipt. It covers one CPU study
(1 torch thread), three archived folds of an existing TRAIN diagnostic,
not new examples or any official test. Actor pilot parents (48) were
excluded. Of 361 existing raw inputs, 341 used the three-slot path,
16 used original higher arities, and 4 were frontend refusals. Four
additional malformed/unsupported strings were checked per fold per mode
outside the clock. Multi-input batches used legacy inference unchanged.

The clock is repeated singleton raw input through strict frontend, features,
reader, priors, original legal semantics and top answer/refusal. Loading,
model construction and prior compilation are excluded. Each arm starts
with fresh reader caches per fold and repeats immediately without clearing.
The original arm used the published research computation, the matched arm
used the same singleton adapter as fusion but the original head, and the
trial included the fallback. Three-arm order rotated by fold and round;
the two layouts reversed order on the middle fold. Round totals sum all
three folds. Compare medians of four totals with the faster control per
cell. Gates: >=8% less time per cell, faster in >=3/4 rounds vs each
control, <=5e-5 mixed score drift, exact decisions and unchanged
conditional stability flags on positive-distinct triples.

| Prior | Reader cache | Faster control (s) | Fused (s) | Reduction |
|---|---|---:|---:|---:|
| shared FP64 | fresh | 1.0731 | 0.8982 | 16.3% |
| shared FP64 | repeated | 0.8757 | 0.6833 | 22.0% |
| compact counts | fresh | 1.1123 | 0.9635 | 13.4% |
| compact counts | repeated | 0.9426 | 0.7124 | 24.4% |

All four rounds were faster in each comparison. Across each layout's
341 eligible cases, no observed change to total or legal order, selected
path, answer, or conditional stability bit. Worst mixed-score drift
5.66e-7; minimum trial legal margin 0.00164758 (rounded down); no fallback
in these rows. The near-tie tests exercise it separately. Compilation added
324,736 numeric-array bytes per fold **besides the retained reference**,
not process RSS. Fold-summed incremental construction took 12.8–15.8 ms;
reported break-even = incremental cost / median time saved per 361-input
pass, not a cold process-start or single-query benchmark. Hardware, thread
settings, model, prompt lengths, query distribution, cache and numerical
scale can change both safety and cost. No transferred performance claim.

