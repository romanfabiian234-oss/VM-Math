# SG4 | When changing the centers breaks the cheapest-upgrade rule

An addendum, **not a replacement**, for [DG3, commit 94b5b133290eb6aa20a1f9b0a52ca4270dd5282c](../directed-evidence-r3/README.md). No data from a language model or natural task. The roles are signs, not fixed spatial coordinates. Each ordered logical edge i<j now has its own known center difference A. Its signed value is

    z = A + s_i u − s_j v,       0 < v < u.

A weak response is |z|; a directed upgrade replaces it with z. Edge coefficients are fixed across sign states and may differ across edges. Every sign vector and every nonempty set of flips is possible. Hamming distance counts changed **responses**. For e symbol errors and r known erasures, the global target remains k=2e+r+1. This study concerns fixed nonadaptive choices on a simple graph with nonnegative upgrade costs.

## Exact distance oracle

The signed values for the four states are distinct. Thus a directed answer changes on every incident nonempty flip. Weak values coincide for two distinct states only when their signed values are negatives. Adding those two signed values gives all cases:

| Flipped endpoints | Weak response can stay unchanged exactly when |
|---|---|
| i only | A=s_j v |
| j only | A=−s_i u |
| both | A=0 |

Thus there are six collision profiles: centered, +v, −v, +u, −u, and all other shifts. The last is injective even without an upgrade. A true zero response need not be ambiguous. When A=±v the outside pivot is j and the possibly hidden target is i; A=±u exchanges these roles. Every ambiguous shifted response always reveals its pivot's sign. If the guard is satisfied, the target is hidden; otherwise it too is determined.

For nonempty flip set S, let I(S) be the incident edges, C(S) the **weak centered** internal edges, and b_j(σ,S) the number of **weak shifted** crossing edges with outside pivot j that hide their inside target exactly when s_j=σ. Then

    min_s d(s,s flipped on S)
      = |I(S)| − |C(S)| − sum over outside j of max(b_j(+1,S), b_j(−1,S)).

Each potential cancellation uses only one sign outside S. The same sign must be used on every incident edge of that pivot; conflicting guards are not separately satisfiable. Choose the larger count for each such vertex independently and assign the rest arbitrarily. This proves attainability, not just a lower bound. The minimum over nonempty S is the true code distance.

`distance(n,E,directed)` returns (distance, flip bitset, baseline sign bitset) with 1 representing +1. E is a tuple of plain integer tuples (i,j,u,v,A,price), n=2…12, i<j unique pair, positive ordered coefficients below 2^32, |A|<2^32, prices in [0,2^32). The direction bitset is a nonnegative plain integer. This is an exponential reference over vertex subsets for small cases, not a practical decoder for large graphs.

## Four vertices suffice to break greedy

Edges 0,1,2 are a centered triangle on 0,1,2 in lex order. Edges 3,4 are (0,3) with A=+2 and (1,3) with A=−2. All have u=5,v=2. Each triangle upgrade costs 3; each shifted upgrade costs 2. Require k=2, i.e. tolerate one known erasure.

* Any flip including pivot 3 changes both shifted answers even when weak. Any nonempty proper triangle subset changes two crossing triangle answers.
* The remaining flip is the entire triangle, not vertex 3. At s₃=+1 the first weak shifted response hides its target, at −1 the second does. With neither upgraded exactly one shifted response changes. With just one upgraded, the other can still be hidden in a suitable world. With both upgraded two always change. Each triangle upgrade adds one change.
* Consequently a design works iff it buys one or more triangle upgrades **or both** shifted upgrades. Starting all directed and greedily downgrading the costliest edges first, even with exact distance checks at every step, buys both shifted edges (mask 24) for **4**. The optimum buys any one triangle (mask 1,2 or 4) for **3**.

Maximal feasible downgrade masks are 7, 30, 29, 27. Set 7 has size three; set 30 has size four. Neither extra edge from 30 can join 7. This is a direct failure of exchange. Even though the all-weak distance is one here, blindly counting both shifted edges as fully informative misses the precision needed for one erasure.

## Why smaller failures are excluded under this contract

**k=1.** Form connected components of all centered edges, including isolated vertices. Within one component weak centered parities identify signs up to a simultaneous reversal. Any generic injective response fixes both endpoints. An ambiguous shifted edge always fixes its pivot. Thus components containing either kind of exposed endpoint cannot flip. In a remaining component every incident shifted edge has its pivot outside and target inside. The component can be hidden in some world exactly when, for each such outside pivot, all incoming guard requirements to that component agree. If they conflict, some target must be revealed. If they agree, choose those signs and flip only this component: the full weak words agree. Additional exposure of other components does not preclude that pair of worlds; all sign states are allowed.

Every flippable component therefore requires at least one upgraded touching edge. One suffices and these choices are disjoint: a shifted edge cannot join two unexposed components, and centered edges never cross components. An empty choice set means impossible. `simple_requirements(n,E)` returns these disjoint edge bitsets; a design meets k=1 iff it intersects every returned set. Thus cheapest per component is optimal and descending-price deletions cannot fail.

**k≥2.** Any feasible instance needs minimum vertex degree at least k by singleton flips. With at most three vertices, or with at most four total edges, a feasible simple graph can only be a triangle or four-cycle with k=2. Each ambiguous shifted edge must be upgraded, because a singleton flip of its degree-two target can lose that crossing by choosing the outside sign. Generic injective edges never need upgrading. After fixing these statuses, every noncentered edge acts as an always-directed pair for the distance calculation. The remaining centered choices satisfy exactly the DG3 constraints, restricted to those optional edges. Heredity and exchange survive this restriction. Therefore the counterexample is minimal in vertices, edges and k **within this simple-graph, unequal-positive, all-sign, logical-response contract**. No minimality claim for parallel observations, dependent signs, arbitrary measurement semantics or adaptive choices.

## Exhaustive finite check

Represent all six edge profiles with shifts (0,2,−2,5,−5,7) and u=5,v=2. For n=2…4 and at most four edges, all 24,687 labeled profiles and 350,043 direction masks were included. The arithmetic oracle formed both absolute and signed responses for 5,860,172 ordered distinct sign-state pairs, then compared 5,232,913 fixed-flip minima and attaining witnesses. All 98,391 profile/threshold checks (k=1…n) matched exact feasibility and weighted cost: 27,438 feasible, 70,953 impossible. All 1,270,106 ordered exchange comparisons passed. One additional entry (the four-vertex, five-edge case above) tested all 32 masks and 480 fixed-flip minima and produced exactly the three listed exchange failures involving mask 7. The integer collision classification, not finite sampling alone, covers other permitted coefficients.

CPython 3.12.16, standard library, assertions enabled. No fit or performance experiment. Every row was regenerated byte-for-byte through EOF before the audit. The 24,688-record stream is 1,748,813 bytes, SHA-256 `cd115969eb6ae2727b71b0298182103697d0bea8506bcd61892285cea6516007`.

```sh
set -eu
sha256sum -c SHA256SUMS
d=$(mktemp -d)
cp d12xa3_*.py dataset.json verification.json "$d/"
cd "$d"
python3 -B d12xa3_shift_data.py --out data.json --threads 1
cmp dataset.json data.json
sha256sum data.jsonl
python3 -B d12xa3_shift_check.py --input data.jsonl --out proof.json --threads 1
cmp verification.json proof.json
```

Independent validation receipt SHA-256 `daba6a0c16d2bea8f26955475d2f6a26af16091997ba19a79fb23084a126734d`: 350,075 direction masks including the obstruction, 83,610,788 direct response-pair checks, 98,395 thresholds. It confirms price 4 versus 3 and the failed extension from 7 toward 30.
