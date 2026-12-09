# Source-backed conditions in Lebl’s Basic Analysis (V360)

[Volume I errata](https://www.jirka.org/ra/errata.html), [Volume II errata](https://www.jirka.org/ra/errata2.html), and the [v2.6 archive](https://www.jirka.org/ra/realanal2-2.6.pdf#page=133) were checked against author HTML for the current statements. All source bytes were hashed, with no redistribution of pages or figures. The six statements amount to **four** mathematical families; the three complex-polynomial claims use the same constant witness.

| Scope correction | Exact counterexample if omitted |
|---|---|
| Nonempty finite set (Exercise 0.3.5) | The empty set has size zero, not a positive natural number in this text's convention. |
| Bounded increasing function (Exercise 3.6.10(a)) | On the positive reals, −1/x is increasing. For any proposed finite extension value at zero, a sufficiently small positive x has still smaller value, impossible for an increasing extension. |
| Complete codomain (Proposition 11.2.7) | In the rational codomain, dyadic lower approximants rₙ of √2 are Cauchy without a rational limit. On {0}∪{1/k}, take fₙ(1/k)=rₘᵢₙ₍ₙ,ₖ₎, and f(1/k)=rₖ, with zero at 0. Convergence is uniform by the tail bound 2⁻ⁿ, and every fixed row limit exists, but the iterated limit is not in the codomain. |
| Nonconstant polynomial (Lemmas 11.5.1, 11.5.4 and Theorem 11.5.5) | The constant 1 has neither a modulus decrease, arbitrary growth, nor a zero. |

For the double-limit result, the explicit completeness premise is absent from the archived proposition but present in the current [statement](https://www.jirka.org/ra/html/sec_swaplim.html). The corrected argument first obtains a Cauchy sequence of row limits and uses completeness before exchanging limits. The current statements for other cases were matched to the author errata; only this one was separately compared to a verified uncorrected edition. Mathematical derivations give the infinite claims, and exact arithmetic checks witness constructions. No training.
