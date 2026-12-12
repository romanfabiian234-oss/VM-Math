# What terminal observations identify

All statements below refer to this **finite formal interface**. Arithmetic on B is expressed in field coordinates for proofs; the learner receives only table IDs. Fields and operations are checked on the compiled payloads, not inferred from numeric order. Names and routing are executed by the existing compiled programs. Offsets are known bijections and do not change support counts or total variation (TV). The observations for a regime share one task-specific bijection m from seven source terminal IDs to B.

## Identification

There are 5,040 maps. For table-only alignment one can distinguish subtraction by noncommutativity and multiplication by its absorber, then check all ordered cells. A field isomorphism over F₇ fixes zero and one and hence all sums of ones. It is unique but not presumed to be the task convention.

Subtract the terminal offset from each observed answer. All seven presentations on a directed edge then give the same equation. From the six adjacent differences, choosing m(0) determines the rest, and each common translation m+c fits. A closing difference adds no constraint. A closing sum changes by 2c, so fixes the translation uniquely. On the difference-only support a new difference is determined, a sum takes all seven values, and a product (a+c)(b+c) takes four values with multiplicities 1,2,2,2 by completing the square. Empty support means inconsistent; otherwise answer only if all admissible maps agree. Duplicate observations do not multiply logical support. A uniform prior conditioned on the observations gives the **uniform distribution on maps**, not a uniform distribution over the four product outputs.

## A restricted calibration obstruction

Let E be the 14 unordered edges of K₇ with the seven cycle edges removed. Both orders were tested. Let δ be the maximum TV from the above predictive distribution on the novel sums and differences. The only model family considered in the following bound is one distribution over all permutations,

    q(π) ∝ exp(Σᵢ θ[i, π(i)]),

or a fixed nonnegative mixture of such distributions normalized to mass 1. The same mixture, with the same weights, must apply to every query in the regime. This does not cover pair potentials, query-dependent routing, hard consistency filtering, or arbitrary neural architectures.

Choose any compatible map m. Write dᵢ = π(i) − m(i) in F₇. Its coordinates sum to zero, since both maps permute all residues. Let D count edges with dᵢ ≠ dⱼ, the number of wrong differences. Let H count edges with dᵢ + dⱼ = 0, the number of sums agreeing with m. For π=m, (D,H)=(0,14). For a different compatible translation both counts vanish.

For a nonconstant d:

* It cannot take just two values: with multiplicities k and 7−k, the sum-zero condition would force k times their difference to vanish. Thus there are at least three classes. If the largest has size 5, it contains at least three deleted cycle edges, hence at most seven undeleted edges, and all other classes are singleton. With maximum size 4 the sum of within-class pair counts is at most C(4,2)+C(2,2)=7. Hence D≥7.
* Write z for the number of zero coordinates. At z≤1 every sum agreement contributes a difference error. At z=2,3,4, the number of opposite pairs is at most C(z,2)+floor((7−z)²/4)≤8 (nonzero opposite pairs form a bipartite graph). At z=5 the five zeros give at most seven edges as above, plus one opposite pair. Therefore H≤8D/7. Swapping two nonadjacent cycle indices realizes D=7,H=8.

Averaging gives leakage P[π incompatible]≤E[D]/7≤2δ and, for any compatible m,

    1/7 − δ ≤ E[H]/14 ≤ P[m] + (8/7)δ.

The lower bound holds because each sum's target probability at m's value is 1/7. This controls the **worst reachable** terminal query, not the average on a sampled subset.

For one unary law all 720 orbits of simultaneous translation have the same probability product: their seven incidence matrices sum to the all-ones matrix. Their common geometric mean is at most 1/5040 by AM–GM and normalization. At least one compatible m thus has P[m]≤1/5040. Substitution gives δ≥719/10800. This is independent of optimizer and iteration count. See `d12xar_bridge_bound.py` for all 117,649 zero-sum vectors and a realizable equality witness.

## How many such experts are enough?

Relabel the source by any compatible map. The compatible permutations now are the seven shifts. Each triple of shifts can be replaced by three distinct non-shifts with identical aggregate incidence, verified for all 35 triples by `d12xar_bridge_width.py`. Consequently the products of the corresponding three probabilities agree for each unary expert. Its third largest compatible probability is no more than the geometric mean of the replacement probabilities, hence at most one third of its incompatible mass.

For at most three experts some compatible m lies outside every expert's top two compatible maps. Its mixture probability is at most leakage/3≤2δ/3. Thus

    1/7 − δ ≤ 2δ/3 + 8δ/7,    or    δ ≥ 3/59 > 1/20.

Four experts suffice **constructively**, not as a trained result. Partition the seven compatible maps into three pairs and a singleton; weight each expert by its block size divided by seven. Allow the union of that block's edges. A pair of shifts differs by one 7-cycle, so it allows exactly two perfect matchings; every singleton allows just itself. All 28 possibilities are checked. Give each allowed edge unary logit log(2²⁰), and all others zero. Each nonmember's weight is ≤2⁻²⁰ times the equal weight of any member. Each block is within 5039/2²⁰ of its uniform reference in TV, hence so is the mixture. Direct exact rational summation gives map-TV ≈1.43049×10⁻⁵. A deterministic endpoint cannot increase TV. The sharp width assertion concerns only the stated .05 worst-query target under this law and support. It is not a general MoE capacity bound. Exact support intersection needs no such approximation.

## Why a jointly identified map can be missed

Let Eᵢ be the compatible maps for observation i. The original optimizer minimized the mean of −log q(Eᵢ). One shared-map negative log likelihood is instead −log q(∩ᵢ Eᵢ). There is no fixed inequality between this quantity and the **sum** of marginal losses. Seven duplicate contexts multiply the sum by seven without changing the intersection. In the three identified fits, sums over the seven distinct observations were 1.915, 1.916, 1.930, against joint losses 29.64, 34.53, 46.13. On the ambiguous fits joint losses were instead smaller. These are analytic diagnostics of the original laws, not new optimization results.

The top two wrong maps together explain every observation but neither explains the entire group. Restricted to them, the mean loss is −(2 log p + log(1−p))/7, minimized at p=2/3 (loss .272792). Frozen losses were .27362–.27572. There are improving directions in the unconstrained simplex, so do not infer a local minimum in score space. When one map is uniquely determined, assigning score 12 to each of its edges and 0 elsewhere gives joint loss ≤log(1+5039 exp(−24)) because any different permutation changes at least two edges. This proves representability, not that gradient descent found the answer. In this case the shared objective is the convex log-partition function minus the compatible map's linear score. For ambiguous support the joint loss alone does not enforce a uniform posterior over compatible worlds.

The separate `d12xar_bridge_joint.check(source,dest,train)` works on TRAIN-only controls (inputs from `d12xar_bridge_replay.check_world(index)`). Two opposite signed readings of repeated observations can leave 1,680 maps if each row chooses its own orientation, but zero if one reading must work throughout. Minimum-cardinality conflicting observation subsets are certified by increasing-size exhaustive search on ≤12 rows. All 18 wrong closing differences failed consistency, with minimum conflicts of 1–4 logical equations. **All 18 wrong sum chords still isolated a unique wrong map.** This is not a noise-tolerance result.

## A prospective correction protocol, not a new score

Retain the six path differences and the closing sum. Two maps differing by a nonzero common translation have Hamming distance one on this transcript. Appending one fixed answer can increase it to at most two. Hence correcting one arbitrary substitution needs at least two extra coordinates **when extending this fixed seven-query transcript**. This is not a lower bound for an arbitrary redesigned or adaptive code.

Append sums on (0,1) and (5,6). For nonzero constant d all three sums change. A nonconstant d has ≥3 levels, so there are at least two transitions along the path. If there are exactly two transitions and the closing sum is unchanged, the first and last levels are opposite and distinct. The second position is in the first or middle level, so it cannot be opposite the first. The first extra sum must change. Distance is therefore at least three, with equality for translations.

`python3 -B d12xar_bridge_distance.py` checks every nonzero zero-sum displacement (117,648), all 277,200 distinct words at distance ≤1 from the 5,040 codewords, and all 36 two-coordinate erasures. Its decoder operates on **distinct unshifted logical answers in field coordinates**. None denotes a known erasure; conflicting duplicate presentations must be resolved or rejected upstream. The guarantee is one substitution **or** up to two known erasures, not both. One substitution plus an erasure can be ambiguous. Erasing all three sums leaves seven worlds. Two substitutions can point to the wrong map under an incorrect one-error assumption. No claims about natural labels, model-driven recovery or automatic correction of repeated examples.

