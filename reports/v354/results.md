# Exact authored interval conventions (V354)

[Lean FRO’s pinned hex-real-roots](https://github.com/leanprover/hex-real-roots/tree/40465b73df86b1ebd046fcb1aa10389b81a41383), Apache 2.0. Read static Var, Chain and specification by verified blob; no Lean code executed. The old local rational-Sturm implementation was reused, not new training.

Verified 13 authored assertions: four finite half-open root counts, five whole-line totals, and four nontrivial square-free chain admissibility checks. Closed intervals disagree on one of four authored finite rows because they include an excluded root at the lower boundary. Treating the admissibility result for a nonzero constant as a statement that the constant is not mathematically square-free would be incorrect: it has no nontrivial chain.

Four separately marked synthetic controls cover repeated, exact endpoint, and degenerate intervals. For example, (1,1] is empty even when 1 is a root, whereas [1,1] contains one distinct root. The 13 authored assertions are drawn from a handful of elementary polynomials, not 13 independent hard problems.
