# Learned implicit-multiplication notation adapter

This train-from-scratch, opt-in local notation head learns insert/keep/refuse from synthetic token-category triples. It never sees literal values, solution labels, factor roles, classroom formulas or derivative examples. Frozen unary/priority and rational arithmetic components consume its explicit-operator sequence. A single ASCII variable name can be mapped to x; distinct names, lexical corruption and ambiguous numeric adjacency are refused. In particular naked `a/bx` is not given a hidden convention; use `(a/b)x` or explicit multiplication. No main path change.

Before evaluation require both weights to classify all 343 local triples in batch and alone, 120/120 on fresh end-to-end expressions and exact certificates, with 90 well-formed affine cases, 18 unsafe-to-interpret syntax cases, and 12 non-affine/undefined/bounded cases. The independent exact oracle and mapping written for scoring never run at inference. The already evaluated textbook panel is not used again for model selection; score the new sealed cases and report refusal limits.

## Result

Both 1,203-parameter heads classified **343/343** local triples after 440 updates. First integration was **119/120** per seed: it solved all 90 fresh valid equations, refused all 30 inappropriate inputs, but returned the wrong error reason for a non-ASCII input. The unchanged sealed re-audit with *frozen weights* and the corrected lexical error classification passed **120/120** in both seeds. No accepted expression changed, no gate was relaxed, and no worksheet was used for fitting or retesting. The opt-in demo supports this interface with `--implicit`; strict notation remains the default.
