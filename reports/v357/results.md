# Coarser witnesses fix overhead, not the default (V357)

This follow-up intentionally reuses all four [V356](../v356/results.md) fixtures, **diagnostic only**. Replace the tight forecast endpoints with x₀/2 and 2x₀ while keeping x₀ itself, where the coefficient shape identifies x₀=1/A. The guard still requires the correct signs, exact one-root counts in the two middle intervals, a complete exact all-roots certificate, and fallback for shape mismatch.

All three arms verified every fixture. In seven rotating runs each, the coarse jump was faster than the tight jump on 4/4 but faster than bisection on only 1/4: in the hardest observed case, median CPU 3.02→2.62 ms, with 299→132 charged splits. On the others, ordinary bisection stayed faster despite more splits. CPU excludes the common Sturm chain construction. Do not change defaults or retune on these four rows.

This batch also verified [13 Lean interval/admissibility assertions](../v354/results.md) and [three CGAL ill-conditioned root isolations](../v355/results.md). No neural fit, checkpoints or evidence of improved language reasoning. The next useful step is source qualification for a genuinely disjoint natural-language scope/evidence task, rather than another timing comparison here.
