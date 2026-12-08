# Rational fallback must preserve valid solutions

The prior fallback stratum had both paths overflow. Add a stronger fresh test before inference: 24 exact solvable systems in the existing input width, with coprime denominators near 3300. The rational minors fit the 24-bit register contract, but after clearing both rows' denominators the integer determinant exceeds that cap. Verify the fallback yields the complete original trace and solution for every one in both seeds. Do not reinterpret a lifted refusal as impossibility. This is an independent correctness test, not a speed comparison.

**PASS, 24/24 each seed.** The workaround did not misclassify a scaled representation failure as mathematical overflow: every original-path certificate and exact solution matched after the lifted path declined. Measured child CPU about 6.8 seconds per seed, record retained.
