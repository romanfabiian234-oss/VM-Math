# Exact repeated-template diagnostic (V2)

**Not a default or an accuracy improvement.** For many calls with the *same masked text* and different numbers, keeping a stable sorted path order performed well. The more elaborate least-witness representation was smaller in numeric payload but slower in the corrected comparison. A repeated-template experiment says little about workloads of unrelated questions.

## Scope and reproduction

Python 3.10+, standard library for the arithmetic tests and the existing [fixed-rank module](../fixed-rank-reachability-r2/). Run here:

```sh
PYTHONPATH=../fixed-rank-reachability-r2 python3 -B -m unittest -v test_d12xar_guard_rank_v2
```

The optional integration adapter additionally needs the [research compact reader](../natural-operators-r2/), including its transitive dependencies and an already loaded, verified, immutable CPU scorer state. Add both sibling directories to PYTHONPATH. The tests exercise the portable arithmetic and binding contract, not the archived model. No weights, input templates or cached predictions ship here.

For one fixed scorer, use `handle = Repeat('order', fixed_singleton=True)` and `epoch = object()`, then `handle.inspect(text, state, epoch)`. A hit requires identical masked tokenizer output, the same in-memory state and the same opaque epoch. Create a new epoch on any weight, tokenizer, runtime, numerical or policy change. Do not mutate a scorer in place. A different prompt is not a hit. Use only trusted internally compiled structures. Dispose the handle after its purpose ends. It retains one masked token tuple and associated state reference in memory; it does not persist text or scores. No service cache is installed.

The score vector must be a finite binary64 singleton, fixed independently of the displayed values. Unsupported magnitude-dependent inference must set fixed_singleton=False, which delegates to the existing standard guard instead of caching. The fast branch only handles strictly positive, pairwise-distinct three-slot integers up to 999,999. Other parseable 3–6-slot inputs use the original logic; unaccepted texts still refuse. Both multiplier orientations, signed outcomes, sixth-digit products, zero or repeated inputs, stale epochs, literal types and first-index ties were checked. Scores conditioned on legality, ensembles of probabilities and different output filters require separate proof.

## Three strategies

* **Order:** stable descending sort of the original scores. Check exact integer legality in that order. After the first valid path, a score gap above the inherited 1e−5 guard threshold ends the search. An eligible competitor within the threshold triggers the same singleton dense fallback as before, including alias ties. This is an existing empirical safeguard, not a proof of a universal numerical error bound.
* **Prefix:** the same order only until a pair of unconditionally legal paths has occurred, or until all remaining candidates are provably too low to matter. Store ranked path identifiers and inclusive threat-window ends.
* **Least:** every path ever among the first two legal candidates remains among the first two at its own least witness, since eligibility of higher competitors can only shrink there. It suffices to retain potential winners and potential second paths close enough to some earlier potential winner. Across 31 witnesses there are at most 62 distinct retained indices. After each representative has a legal candidate, every input has one too, because this includes the always-legal domain's minimal witness. A lower suffix can be dropped once it is outside the margin of the lowest possible first. When replaying a retained winner, its precomputed end index is the last retained rank whose original score is within the threshold. Skipping a threat would require a true top-two candidate to have failed this necessary condition. Every surviving threat is independently checked for eligibility.

The type checks in V2 apply before comparing replay context. V2 was independently regression-checked. The portable suite compares two compression strategies on 40 rankings × 244 coordinate cases (19,520 comparisons, not 19,520 distinct prompts). It includes guard-boundary cases; observed natural rows did not trigger a dense fallback, so branch evidence comes from designed controls.

## Matched measurements

One CPU thread. Frozen compact models, three original source folds, exposed TRAIN only. Each eligible input was processed once with no existing handle, then repeated with three deterministic replacement triples, in order: (1,2,3), (999999,999998,999997), (12,3,4). All substitutions passed exact masked-token checks. They are timing controls, **not** new plausible mathematical problems. The 23 other inputs were run once, including four refusals. Timing includes strict parsing, query-time scoring when needed, constructing the per-template data and checking eligibility. Model reconstruction, garbage collection before a pass, the shared one-time least-coverage proof (2.188 ms) and handle disposal are outside. Each arm clears the same extraction caches at pass entry. Four cyclic rotations, offset by fold, give each strategy all order positions. The control recomputes the guarded reader every time. The ranked variants bind only within each original-plus-repeats group. In all 25,072 checked trace entries, path, answer/refusal and fallback flag agreed with the frozen guarded reference. This count includes checking the baseline against its own reference, not independent prompts.

Medians of CPU-machine wall times in milliseconds, not per-question numbers:

| Method | All 409 originals | First on eligible 386 | Mean repeat pass over 386 | First + 3 repeats on 386 |
| --- | ---: | ---: | ---: | ---: |
| Recompute guarded | 1335.13 | 1213.67 | 980.33 | 4154.68 |
| Cached simple order | 1225.02 | 1111.66 | 38.55 | 1229.15 |
| Cached prefix | 1233.59 | 1118.94 | 39.22 | 1236.61 |
| Cached least | 1296.12 | 1184.24 | 41.31 | 1308.27 |

On a repeat pass, 980.33/38.55 ≈ **25.4× versus fresh guarded rescoring**, not versus another cache and not one-shot speed. Over first plus three repeats the ratio was about 3.38×. The simple order had a lower observed cumulative median than fresh guarded scoring with 0, 1, 2 and 3 additional repetitions, so in this comparison the first crossing was already at zero extra repetitions. No universal cold advantage is inferred. Least did not break even versus order: in V2 both its first pass and repeat slope were slower. No larger fit or deployment follows.

Sum of numeric payloads across the 386 eligible templates if all stored, excluding tokens, weights and Python container overhead: order idealized binary64 plus byte indices 500,256 bytes; prefix 4,118 bytes; least 2,336 bytes. The actual adapter retained a single template, not this collection. Small numeric payload is not a resident-memory claim. Prior experimental timing is not attributed to this corrected adapter.
