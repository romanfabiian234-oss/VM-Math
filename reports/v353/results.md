# Candidate root regions are not root counts (V353)

[IntervalRootFinding.jl's pinned test file](https://github.com/JuliaIntervals/IntervalRootFinding.jl/blob/8a82a589b16ff721e1088ed2888348076d476d4a/test/roots.jl), Git blob `c0b9c931ce5346731d7728989a8033adcd0fa40a`, was used as read-only mathematical source data. No Julia code was run.

Twelve scoped diagnoses preserve the domain of the original expression. Four of the cases with an explicit output-region count illustrate why that number cannot be copied as the count of actual real roots: an undefined removable point, a double reciprocal with two excluded points, a rational expression with one hole and one genuine root, and a branch evaluation uncertainty separate from its genuine root. The library explicitly marks such regions unknown; this is not a claim that it misclassifies them.

Other cases separate repeated multiplicity from distinct roots, a strictly convex function with an even zero from a sign change, an empty logarithm domain from a nonempty positive slice, and a limit at infinity from a finite root. The square-root example's comment gives ±6, but squaring the nonnegative equation gives x²=8 and the correct roots ±√8. Its three tested interval counts still agree. Root isolations for the factorized polynomial use rational square/cube-root bounds and disjoint intervals.

These are manually scoped derivations plus exact checks on a single static test corpus, not a generic Julia parser, package correctness test or neural training set. A next diagnostic can use an independent exact polynomial source to test interval endpoint and multiplicity semantics, before considering any learned policy.
