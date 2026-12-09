# Sparse root-radius diagnostic (V355)

Verified the three difficult numerical fixtures from [CGAL 6.1.1’s pinned root isolator tests](https://github.com/CGAL/cgal/blob/08b27d3db14039d926c3a89d12955aa28fd55171/Algebraic_kernel_d/test/Algebraic_kernel_d/include/CGAL/_test_real_root_isolator.h), blob `ce3d7b3fda1240fb7f0b70aef7355357c4bb4595`. Source credits Michael Hemmer and the INRIA collection; test source is LGPL-3.0-or-later or commercial. It was not built, executed, or copied into VM-Math. Coefficients follow the fixture operations; an inaccurate scaling comment was not used as data. Shared basic factor and Wilkinson examples were excluded.

The alternative selects a power of two m satisfying |a_j/a_n| ≤ m^(n−j) for all lower coefficients. At |x| ≥ 2m, the magnitude of their sum relative to the leading term is bounded by a finite geometric series below 1. Both starting radii use the same Sturm chain and exact half-open bisections, total count, bracket cap 2048, width ≤2^-20, and independent Fraction-Horner endpoint checks. No bracket omitted.

| Fixture | Exact roots | Coefficient-max vs sparse splits | Single search CPU, ms |
|---|---:|---:|---:|
| Kameny 3 | 3 | 154 vs 123 | 2.61 vs 2.21 |
| Kameny 4 | 4 | 337 vs 192 | 28.45 vs 7.41 |
| Large/small cluster | 4 | 871 vs 409 | 46.08 vs 9.00 |

This is a three-case study. CPU numbers are one measured search each, not repeated end-to-end timings. No recommendation to change the default on other polynomial families.
