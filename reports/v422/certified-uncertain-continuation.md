# V503–V504: Safe continuation only where predicted-state error is bounded

V501–V502 showed that exact suffix execution with inaccurate predicted prefix states is not enough. These experiments address the narrower question: given externally justified error bounds, does a choice remain correct throughout them?

- **V503:** monotone propagation through release and deadline gates certifies an exact interval for each continuation. On 4,800 generated families and 249,245 explicit combinations, it safely certifies 3,936 cases, compared with 2,786 for a simple worst-case Lipschitz bound. For instance, finishing either branch before its next release can make some timing error irrelevant.
- **V504:** for two branches known to share a common clock offset, cost difference is piecewise affine, so scan both branches' breakpoints and interval endpoints. All 5,100 complete comparisons agreed with 56,501 direct offset evaluations; 4,523 robust decisions vs 3,470 from discarding correlation. A simple endpoints-only comparison misses an interior extremum in 94 cases.

These are exact mathematical guarantees conditional on supplied intervals or a verified common offset. They do not establish model calibration, natural-language transfer, or that independently predicted branches share error. Keep model outputs uncertified when the error assumption is not independently supported.

**V505 (mixed errors):** independently bounded residuals can coexist with one genuinely shared bias. Opposite residual extrema and exact shared breakpoints give a checkable certificate. 125,414 explicit realizations over 2,600 families confirm the calculation; 2,401 certified vs 2,280 with independent boxes. Incorrectly assuming perfect correlation produced false certainty on 95 cases. Only use this route with evidence for the error decomposition.
