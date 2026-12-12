# DG3 | Cheapest robust direction labels for centered pair answers

**What can a numeric label identify?** For a fixed set of candidate observations, this module computes the cheapest subset that must be signed rather than absolute to determine all unknown sign roles under a stated corruption budget. It never contacts anyone, generates user questions, learns from prose, estimates label frequencies or changes a parser.

## Narrow evidence contract

A vertex i has one unknown sign s_i ∈ {−1,+1}. Every sign vector is possible. A **logical edge** e=(i,j,u,v,c) with i<j has measured values L+s_i u and L+s_j v, with known u>v>0 and one common center L. Offsets u,v are edge-specific calibrations; vertices share a sign, not one fixed physical scalar across edges. Take L=100 for the fixture. A weak answer is |s_i u−s_j v|, and a cost-c upgrade replaces it with s_i u−s_j v. The choice of upgrades is fixed before seeing any answers. This is not a model for correlated hidden roles, shifted centers, adaptive clarification, unknown coefficients, or repeated independent votes from copies of one label.

* A weak answer is u−v for equal signs and u+v for opposite signs. It determines only parity.
* A directed answer is one of ±(u−v), ±(u+v). Its sign gives s_i, and parity gives s_j. This is **one** logical answer: one substitution may change both signs. Equal or zero offsets can collapse that alphabet, so the API refuses them rather than extending the proof.
* With e arbitrary substitutions and r known-position erasures, uniform unique recovery holds exactly when the minimum Hamming distance is at least k=2e+r+1. Sufficiency follows by the triangle inequality after puncturing. If two words differ on d<k sites, erase up to r of those and split the remaining differences into two sets of size at most e. A received word exists within budget of both. Distinct sign states emitting identical words count as distance zero.

## Minimum-cost nonadaptive design

Write δ(S) for edges crossing a nonempty vertex set S, E[S] for internal edges, I(S) for edges touching S, D for directed upgrades and Y for the complementary downgrades. Flipping the signs in S always changes exactly

    d_D(S) = |δ(S)| + |D ∩ E[S]| = |I(S)| − |Y ∩ E[S]|.

Indeed all crossing parities flip; internal parities do not, while every internal directed pair changes. The distance is independent of the starting signs. A disconnected graph with just absolute answers has an independent reversal symmetry in every component. Even with all directed the minimum is the smallest vertex degree: each I(S) contains the edges of any one vertex in S, and singleton sets attain that lower bound. If this is below k return an impossible-cut witness.

**Why descending-price deletion works here.** Start all directed; try downgrading edges in descending cost, breaking equal costs by lower edge index. Accept the downgrade only if every d_D(S)≥k. Feasibility of Y is hereditary. Hold any feasible Y fixed: its distance is submodular because incident-edge count is submodular and internal-Y count is supermodular, term by term. If tight sets S,T intersect, the distance of their union and intersection sums to at most 2k. Both sets are nonempty, so both are tight. Maximal tight sets are therefore disjoint.

Suppose feasible Y,Z have |Z|>|Y|, but no edge from Z∖Y can be added to Y. Each blocked edge is internal to a tight set of Y. In each maximal such set T, Z has at most |I(T)|−k internal edges, exactly the count already in Y. These internal edge sets are disjoint, and outside them no new edge of Z exists. This contradicts |Z|>|Y|. Thus downgrades form a matroid, even when some elements are forbidden. Greedy is maximum-cardinality on each price prefix; multiplying these prefix maxima by successive nonnegative price drops and summing proves maximum saved cost. Equivalently the retained upgrades have minimum total price. A failed downgrade returns a cut with that edge internal; this cut is tight when the edge is restored and remains tight thereafter. Quantification is over all sign states and all corruptions within the budget, not average risk.

## Constructive decoder and certificate

Build a root. A directed observation gets **one** incoming unit-capacity arc from the root to its own observation node, and one-way outgoing arcs of capacity |E|+1 to both endpoint vertices. No endpoint-to-observation arc or extra parity copy exists. A weak edge between vertices has unit capacity shared across directions. For any cut whose vertex side away from the root is S, the cheapest observation-node placement charges one unit for each directed observation touching S and one per crossing weak observation. Thus the minimum capacity for that S is exactly d_D(S).

For each target separately search for k unit augmentations. A failed search returns a residual source-side reachability cut with capacity below k. On success, opposite weak-edge traversals cancel in the antisymmetric net flow. Remove k simple positive-flow paths; cycles may be left unused. Each path starts with one directed symbol and propagates a sign through weak-edge parities only. Within one target the paths share **no logical response**, though paths to different targets may overlap. At most e+r votes can be spoiled or lost, leaving at least e+1 correct votes and at most e wrong votes. Check the proposed full word against the nonmissing observations before accepting it. No large powerset is required in this solver: the bounded implementation uses at most k breadth-first augmentations per target, per candidate design. Exhaustive powersets are for the independent reference comparison only.

## Typed API

```python
from d12xa3_sign import design, Decoder, emit
edges = ((0,1,5,2,1), (0,2,5,2,2), (1,2,5,2,3))
result = design(3, edges, 2)  # can tolerate one erasure
assert result["status"] == "ok"
mask = result["mask"]         # bit p upgrades input edge p
word = emit(3, edges, mask, (1,-1,1))
decoder = Decoder(3, edges, mask, 0, 1)
assert decoder.decode((None,)+word[1:]) == ("unique", (1,-1,1))
```

Each instance is a simple graph: 2…32 vertices, tuple of distinct endpoint pairs in plain integer tuples (i,j,u,v,c), 0≤i<j<n, 0<v<u<100, 0≤c<2^32. Distance target k is a positive integer ≤10^6. The alternative result is `{"status":"impossible","cut":S}` with vertex bitset S. An insufficient decoder mask, invalid types, duplicate pair or unsupported parameters raise ValueError. Decoder budgets are nonnegative integers ≤10^6. A logical answer is an integer of magnitude below 2^128 or None for an erasure. An in-range but impossible alphabet value counts as a substitution. Refusals return ("too_many_erasures", None) or ("inconsistent", None). A unique in-budget interpretation is not proof of the actual source: beyond budget an adversary can force acceptance of a different word. Use trusted unmodified decoder objects only.

## Exact checks and obstruction

All 1,098 simple labeled graphs on n=2…5 and all 59,808 upgrade masks were checked against 1,841,652 numeric comparisons from the all-positive reference to its nonempty flips. The distance identity above extends these comparisons to every starting state. Of 5,404 graph/target pairs (k=1…n), 4,298 were impossible; all 1,106 feasible cases matched exhaustive minimum prices. Checks included 6,447 price prefixes, 1,470 retained tight cuts and 7,056 path witnesses. Costs are a frozen deterministic assignment per graph, not all weight vectors.

* Two K4s, bridge 3–4, k=3. Flipping either entire clique changes just one crossing response plus the directed edges internal to it, hence at least two upgrades in each clique are necessary. The cheapest feasible design has four upgrades costing **18**, internal costs 1+2 and 7+8. The four individually cheapest edges cost 10 but all lie in the left clique. Even with minimum degree 3, a single erroneous weak bridge response 31→49 gives a fully consistent word for the **wrong** signs on the right and defeats pure cycle-consistency checks. Under the optimal design two errors can still force the wrong accepted sign at vertex 0, beyond the promised one.
* Complete K5, k=4. Minimum price 7; one arbitrary logical answer can be wrong while another is missing.
* In the two named designs, 50,272 deterministic scripts recovered all latent vectors, including 23,552 bridge erasure cases, 13,568 bridge substitution scripts and 13,152 K5 mixed scripts. Of the attempted mutations, 4,224 leave weak symbols unchanged (both endpoint signs flipped). They are retained as controls, not independent attacks. Eleven malformed cases were refused. No real-world performance or accuracy claim follows.

## Reproduction

CPython 3.12.16 standard library, CPU, assertions enabled. No external datasets, RNG, split, fitted state or benchmark timings. All graphs, costs, script signs, erasures and mutation positions are enumerated in a fixed order. Mutation code 1 flips the left sign, 2 the right, 3 both, 4 substitutes impossible zero, 0 leaves the response untouched. [dataset.json](dataset.json) stores code and input hashes. Both streams were checked byte-for-byte by a second generation through EOF before verification.

```sh
set -eu
sha256sum -c SHA256SUMS
d=$(mktemp -d)
cp d12xa3_*.py dataset.json verification.json "$d/"
cd "$d"
python3 -B d12xa3_sgdata.py --threads 1 --out data.json
cmp dataset.json data.json
sha256sum data.graphs.jsonl data.channel.jsonl
python3 -B d12xa3_sign_check.py --threads 1 --graphs data.graphs.jsonl --channel data.channel.jsonl --out checked.json
cmp verification.json checked.json
```

The graph stream SHA-256 is `28273dbe9de8ef149325aae990ccbd93bf56108e18f10c0f2c53879d6a419f27`; corruption stream `11d294a05f9ae6494ef558bfe5376703a66110851f7b0a79d168a4c5db424d70`. The historical audit includes the original weighted instances and witnesses. The centered and unequal-center contracts must not be conflated.

Independent audit receipts: data SHA-256 `f7ae7d1d01c3e7df02488d6803d7e79d5f694bd740cb87f31e8f420e22e9dede`; proof SHA-256 `1d333d5da0cd7ee109895ff2f16e8c526d3ac7c4341208ce87073b6ac736cddc`. The independent proof check covered all 5,406 weighted designs including both special cases, 106,990 augmentation certificates, and compared all 50,272 script decodes with exhaustive nearest codeword controls. It did not fit a model or query a real source.
