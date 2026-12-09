# Source-integral semantics and exact scoped verification (V347–V352)

The final transfer check reads [SymPy's pinned tests](https://github.com/sympy/sympy/blob/16fa855354eb7bcabd3fe10993841e03b1382692/sympy/integrals/tests/test_integrals.py), blob `41e1ef3aa36334189f14cf734ac2ad26d001b506`, as static AST only. On five related rational integrands, it checks a partial-fraction certificate by clearing the exact polynomial denominator. Each has at least one nonzero interior simple-pole residue, making the ordinary improper integral divergent even when equal cutoffs cancel that pole in the principal value.

**9/9** selected source assertions matched exactly as combinations of rational terms, logarithms, arctangent and π. **Eight** are finite principal values but are not convergent ordinary improper integrals. One whole-line principal value itself diverges because a constant remains in the tails. The cubic, a singular boundary, a different integration variable and API error cases are outside this deliberately narrow checker.

| Experiment | Verified result |
|---|---|
| [V347](../v347/results.md) | 2/2 algebraic/log endpoint cases after exact rewrites; closed-grid derivative method ineligible |
| [V348](../v348/results.md) | Log coordinate 7/7 vs endpoint-aware dyadic x mesh 6/7; slower on the six joint successes in the measured searches |
| [V349](../v349/results.md) | Three GNU GSL analytic scope checks; two source-comment discrepancies found and explained |
| [V350](../v350/results.md) | Wrong function name caused a pre-result failure; no evidence counted |
| [V351](../v351/results.md) | Exact ordered piecewise 12/12 vs reversed priority 2/12 |
| V352 | Nine principal-value checks over five related source integrands |

The sources here provide mathematical regression diagnostics. Different libraries supply different problem types, and their related rows are not a shared, independently attributed train/test panel for any learned policy. No neural training, weights, or change to the main model. Retain direct-first verification where it works; do not make the more expensive chart the default. A prospective test should use disjoint source claims and separately label applicability, exact proof and problem type.
