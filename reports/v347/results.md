# Endpoint-aware exact integration diagnostics (V347)

Two cases from [the pinned Boost.Math 1.89 test source](https://github.com/boostorg/math/blob/5e088ffe2ed0e237b9069e3a7352865283d8f196/test/tanh_sinh_quadrature_test.cpp), blob `ffd55352b15e24483d574e1cac3381c6a304300b`. The file was read as static data and verified by Git object hash; no test code was built or executed. The quarter-circle example is credited by the source to an earlier quadrature comparison, so the two examples do not count as a validation split.

A closed-grid midpoint strategy correctly abstains without a finite bound on the required derivative, before making any claim about the integral. Two different certificate constructions verified both targets at the independent tolerance 1e-6, each at its fixed 1024-term/cell cap:

| Source integral | Certificate | Enclosure width |
|---|---|---:|
| Product of endpoint logarithms on [0,1] | Positive power series with integrated rational terms and tail bounded by 1/(2N²) | 4.77e-7 |
| Quarter circle on [0,1] | Rational substitution, including Jacobian, then exact midpoint plus interval second derivative | 6.09e-7 |

For the quarter circle, x=2t/(1+t²) maps [0,1] continuously and monotonically onto [0,1]; the nonnegative square root equals (1-t²)/(1+t²) there. The transformed integrand is smooth through both endpoints. Midpoint bounds use |f″| h³/24 per panel. The logarithm series has nonnegative integrand terms on the open interval, permitting monotone convergence; its tail comparison is to the integral of t^-3 over [N,∞). Targets with π are checked conservatively against the full rational π interval. The count of rational series terms is not directly equivalent to a count of derivative panels. These are two verifier diagnostics, not a comparison with Boost's routine or claimed original tolerance. No training, checkpoints, or neural performance inference.
