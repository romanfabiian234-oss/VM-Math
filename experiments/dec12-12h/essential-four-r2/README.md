# Which traces exceed three physical arguments?

Two distinct results: (1) a portable, finite proof for read-once arithmetic on **independent** positive integers; (2) a descriptive diagnosis of existing GSM8K TRAIN calculation graphs. Neither measures language understanding. No training, forecasting, model selection or official evaluation. No default changes.

## Portable theorem

Run `python -B d12xar_essential_four.py` (standard library, Python 3.12). There are five full ordered binary shapes, four literal operations at each of three nodes, and 24 permutations of four distinct slot indices: **7,680 ASTs**. For each tree and each of its four coordinates the constructor returns two assignments agreeing everywhere except that coordinate. Both executions have strictly positive inputs, strictly positive integral intermediate values, and different strictly positive results. Division is exact, not real or floor. All **30,720** pairs replayed. The largest input used was 12 (search cap 16); no minimal input bound is claimed. Different slots may have equal values.

The constructor tabulates achievable scalar values for a fixed subtree and two attainable outcomes for a subtree with one varied coordinate. At each split it appends the same sibling assignment to both worlds. This is valid because subtrees have disjoint leaves. Finite search is used only to find **positive certificates**: `verify` checks the paired worlds against the literal tree independently of the search. A missing witness would not establish non-essentiality. Leaf arguments are permuted back to the requested physical order before replay.

Any fixed computation that reads at most three of these four independent coordinates omits some coordinate. It must give the same answer on that coordinate's two worlds, a contradiction. This is about a fixed set of inputs, not a selector that can itself inspect all four values. It does not apply to constrained co-reference, units, correlations among inputs, or a model that has access to additional information. A source annotation is not proof of a problem's semantic interpretation.

## TRAIN coverage diagnostic

The separate aggregate `depth.json` summarizes existing, repeatedly exposed TRAIN graphs. Raw source: [OpenAI grade-school-math, TRAIN](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl), SHA-256 `17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465`. Restricted to a locked pool of 2,284 old TRAIN stems, after strict numeral filtering, earlier reserve and actor-pilot exclusions, duplicate control, complete exact marked operations, unique numeric references with every step connected to the answer, no ungrounded numeric constants, 2–6 input positions and up to six operations. This yielded 767 eligible graphs. Numerical reference uniqueness can still be semantically wrong. The original coverage receipt and supplement remain separate. No row data, per-example forecasts or answer keys are bundled; the exact historical subset requires its private exclusion ledger, not just the public dataset.

| Candidate | Some numeric hit | Certified signed partial map (initial) | Certified after supplement |
|---|---:|---:|---:|
| Return an input | 43 | 0 | 0 |
| One binary action, distinct inputs | 112 | 11 | 11 |
| Two binary actions, three distinct inputs | 485 | 375 | 381 |
| Union of these programs | 527 | 386 | 392 |

All exact-map claims preserve intermediate definedness over independent signed integers. Positive certification used literal tree identity, established signed aliases, or division-free polynomial coefficients. A numerically successful candidate was ruled out only by a concrete world witnessing unequal values or definedness. Six originally unresolved candidates were **not** accepted by bounded testing. They all reduce to one identity: for sign s in {−1,+1}, `s(ab−c)/a = s(b−c/a)`. Both sides are defined exactly when a ≠ 0 and a divides c, since a divides ab. For nonnegative inputs and nonnegative intermediates also require a > 0 and s(ab−c) ≥ 0, equivalently s(b−c/a) ≥ 0 on this domain. This is not a general cancellation rule. In particular it says nothing about the identity of a requested intermediate register.

The initial paired certificate covered 185 graphs with ≥4 essential coordinates using positive inputs bounded by 999,999 and nonnegative exact intermediates. Of 132 direct four-leaf graphs, 122 were in that set. The portable construction certified the other 10 as well, yielding **195/767** in the union, not 185+132. This is a lower bound, not a complete count. No claims about the original language holding under arbitrary value changes.

Independent verification separately reconstructed 7,680 ordered ASTs and replayed 30,720 pairs. In the historical application, all 2,396 original saved coordinate pairs admitted nonnegative intermediates, **not** strictly positive ones: 42 touched zero. The 528 supplemental pairs (132 direct four-leaf rows × 4) were strictly positive. Do not add these checks together as new examples. The six terminal identities can change a requested earlier register: at (a,b,c)=(2,3,4), the plus-sign identity gives first values 6 and 2 but final 1 in both versions.

A proposed one-step versus two-step learning study stopped: no input arity had 60 independent template groups on both sides; in particular arity three had one direct one-step group versus 340 direct two-step groups. Returning a numeral is not evidence that a question requests that numeral. Separately, **all 132** direct four-leaf rows were already in an earlier 588-trace supervision cohort. No unseen-arity fit, transfer or held performance is claimed.
