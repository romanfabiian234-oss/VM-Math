# V672–V673: Exact inequality cells and excluded points

## Factored rational inequalities

Partition the real line by ordered numerator zeros, denominator zeros, and original excluded points. Initialize the far-left sign from the coefficient and total parity, and propagate by toggling only at odd combined multiplicity. Evaluate the breakpoint itself separately: zero and undefined are different, and an even-multiplicity root can create an isolated solution. Original holes remain excluded after algebraic cancellation. Merge only a contiguous run of accepted cells into an interval.

Across 1,700 original fixtures, 20,336 exact product-substitution probes matched the certificate, including 459 isolated components. Dropping original holes or canceling shared factors without retaining their poles admitted 1,402 forbidden points across the fixtures. For a single synthetic 650-breakpoint benchmark, sweeping achieved median 0.645 ms vs 147.154 ms for direct parity rescans of every cell. This is a scoped CPU-time comparison with already factored input, not a benchmark of a general equation solver. The manually typed first rational example in [Lamar's inequalities notes](https://tutorial.math.lamar.edu/Extras/AlgebraTrigReview/SolveIneq.aspx) yielded the author's correct two-component solution.

## Radical inequalities

Within the original domain A≥0, compare sqrt(A) and B by signs first. If B<0, sqrt(A)>B regardless of A−B². Otherwise the sign of A−B² is the sign of sqrt(A)−B. For the typed family A=(x−r)(x−s), B=±(x−t), A−B² is linear or constant; the proof partitions at the domain, right-hand-side and difference roots, plus original holes. On each cell these signs cannot change. Keep endpoint selection and strictness explicit.

Across 1,700 generated fixtures, the guarded cell construction agreed with 17,714 independent value checks; 8,476 used enclosures of irrational roots. The domain-aware but unguarded squared comparison disagreed in 3,142 probes across 1,027 fixtures. This is execution on a typed family with rational breakpoints, not a text parser result, and no model was trained or promoted.
