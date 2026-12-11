# V656–V662: exact counting of projections, order, and requested observables

**Scope:** affine 2D bounded rational polygons, mixed linear congruences, integer feasible pairs. These are exact computations from supplied mathematical plans and a small frozen directive audit. No neural weights changed, and no end-to-end natural-language math gain was established.

## Exact execution

| Stage | Checked outcome |
|---|---|
| V656 | All 2,400 direct checks matched joint pair counts and distinct first-coordinate projection; they differed in 788 cases. In one calibrated 300,000-column fixture, both algorithms gave 622,640 pairs and 276,348 distinct first values. Median process time 277.942 ms scanning vs 0.133 ms envelope/floor sums, over seven paired runs; fixture-specific, not language/model speed. |
| V657 | 2,250 independently enumerated checks matched for both coordinate projections, ordered pairs and unordered classes. In 181 cases the four counts were all distinct; in 822 the inappropriate full-symmetry formula gave a different result. |
| V658 | 8,200 independently enumerated observables across 2,050 bounded cases. Counts of possible sums and differences differed in 274, and count of possible sums versus number of feasible pairs differed in 470. Three wide exact hand-checkable arithmetic cases also passed. |
| V661 | 7,500 rank requests on 1,500 independently enumerated feasible sets, including invalid requests; returned 4,011 verified witnesses. A 42-digit rank in an arithmetic progression was selected without materializing the values. |

On a fixed lattice column, vertical positions differ by a positive step q. On each rational envelope segment, split at vertical width q. Width < q gives at most one point per column, so pair count equals distinct-column count; width ≥ q guarantees at least one, so all such columns count. The exact integer splitting is done after clearing denominators; equality must go in the second branch. Counting by signed Euclidean floor sums then avoids scanning.

To forget orientation without assuming symmetry, write S for admissible ordered pairs, τ for swap, D for the diagonal within S. Each pair with a reversed partner in S is counted twice off the diagonal, whereas singleton orbits, including asymmetric admissible pairs, are not. Thus unordered class count is |S| - (|S ∩ τS| - |D|)/2. This computes classes with at least one admissible orientation, not the different problem of requiring both orientations to be feasible.

For a nonzero integer linear observable with coefficients a,b, divide by gcd(a,b), then complete the primitive row to an integer matrix with determinant 1 using Bézout. Its inverse is integral, so transform all original constraints and project onto the new first coordinate. Scaling the projected value back by the positive gcd preserves cardinality and order. Prefix projection counts then support exact rank selection. A point recovered on the chosen column is a witness of attainability; prefix counts certify its rank. The method is scoped to a finite 2D affine model, not arbitrary nonlinear quantities or general order relations.

## Goal and domain audit

- **V659:** frozen directive scoping 12/13 on original development clauses versus 2/13 for whole-text keyword cues. No learned language fit.
- **V660:** 24 different authored challenge directives reused across 610 mathematically discriminating, independently enumerated regions. Do not treat 14,640 combinations as independent language prompts. Scoped accuracy on referent **and proof flag** was 11/24 versus 6/24. It handled 6/6 direct distractor controls, but only 2/6 alias/anaphora, 3/6 explicit or implicit proof requests, and abstained on all six overloaded paraphrases. It abstained on all six separately ambiguous or unsupported synthetic examples. In the proof-request family the global baseline got all 3,660 numbers right without identifying any proof obligation; the scoped version had 1,830 such deceptive numerical matches. No generated proofs were scored.
- **V662:** five distinct public human roots outside the bounded-polygon planner. The frozen scope logic accepted the **wrong** problem type on the residue-collision question (a minimum-cardinality guarantee, not count of ordered pairs); only 4/5 correct abstentions. Twenty-five different residue classes give a packing witness but the collision guarantee requires an extra pair. Mere occurrence of an explicit number-of-pairs request is insufficient for safe routing. No automatic promotion.

Primary sources for V662: [University of Washington CSE390D counting handout](https://courses.cs.washington.edu/courses/cse390d/24au/handouts/14.pdf), [University of Houston calculator contest](https://mathcontest.uh.edu/Exams2011/calculator.pdf), [CSU Bakersfield 2024 Math Field Day](https://www.csub.edu/math/_files/math_field_day/contests/2024/IndVAR2024.pdf), [Purdue counting assignment](https://www.cs.purdue.edu/homes/spa/courses/sa12/h8.pdf), [Oscar Levin, Counting with Equivalence](https://discrete.openmathbooks.org/more/mdm/sec_basic-quotient.html). Human-source excerpts are not redistributed and were not used for training or tuning.
