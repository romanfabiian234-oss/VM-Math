# Exact reference ambiguity: how much conditioning suffices?

This is an identifiability theorem for a supplied arithmetic transcript. It does not identify human intent in prose, guarantee a successful statistical fit or presume that two unrelated occurrences with the same observed number denote one variable.

## Scope

A nonempty ordered transcript supplies exact operand values, operations and output values. Physical sources are available initially; an operation creates a new register only *after* its two ordered operand sites. The candidate list of each site consists of **all** equal-valued sources already available, with distinct occurrence and register IDs. A world assigns each site one candidate. Reuse is allowed. Every nonfinal register must be consumed at least once. The terminal is the last register. This criterion exactly enforces connected ancestry here: every prefinal node must have an outgoing edge in a finite forward-only DAG.

Assume at least one legal world. Equal values induce independent **feasibility** groups, not necessarily statistically independent random variables. A group may lack a physical source altogether. No read-once restriction, arbitrary candidate deletions, inferred units or unannounced guard is allowed. We count ordered assignments, including alternatives equivalent as final functions. We never swap operators or claim that moving between feasible worlds preserves a function.

A single-site scope gives the conditional distribution at one ordered operand given **all** other assignments. A pair scope gives the conditional distribution of two ordered operands **jointly** given all the rest, allowing both, just one, or neither to change. A fixed scope is available in every feasible conditioning context. This is about full conditional laws, **not** a count of observations, labels, training examples, or adaptive yes/no questions.

## Why components matter

For two feasible worlds equal off a selected scope, the conditional odds are their joint mass ratio. Join every such pair. For strictly positive laws on this common finite support, knowing all these conditionals determines a law up to one scale factor per connected component. Indeed along a path ratios multiply; conversely reweighting whole components by arbitrary positive constants and normalizing preserves every available conditional. A per-context failure says nothing by itself about estimability of shared weights from other contexts.

## Exact single-site count

Within one value group, index the k mandatory registers oldest first, 1 through k. Write S_i for the ordered set of sites that can use i. These are nested suffixes of the sites for this value, S₁ ⊇ … ⊇ S_k. Necessarily |S_i|≥k−i+1. Together with nonempty site lists these inequalities suffice: reserve distinct eligible sites for mandatory registers youngest first, then fill any remaining sites freely.

Call a suffix **tight** if equality holds. If j is the earliest tight index, all sites of S_j must bijectively take registers j,…,k. They cannot change by one-site moves: each currently carries the sole use of a required source. For every frozen bijection the remaining feasible assignment set is identical. The number of one-site components is

`product over value groups of product from i=j to k of (|S_i| − (k−i))`.

Empty products equal one. The factors count compatible bijections by filling from the youngest back. The number is not a statistical mass or a uniform bound on component probabilities.

**Why there is just one residual component.** Remove the frozen sites and users. All remaining required suffixes have strict slack; removing the same tight block from each reduces the number of eligible sites and required IDs equally. Keep only the unpinned sites and as-yet unsecured registers. A free site is one whose source is optional (including already secured registers) or occurs at least twice among unpinned sites.

Take the youngest unsecured register i and choose the earliest remaining eligible site p as its canonical position. If p already holds i, pin it. If p is free, overwrite with i. Otherwise it carries a unique other required ID u. There is a free site: strict slack at the oldest remaining requirement gives more sites than requirements. Choose the latest free f. If u is eligible there, copy u to f then put i at p. Each step retains coverage. If u is not eligible there, p lies after f. Every site after f carries a distinct, unique required ID. If none is eligible at f, those IDs and all later-born requirements have to occupy just the sites after f. Their oldest such suffix is tight or deficient, contradicting strict slack. So some later site q carries an ID already eligible at f. It is not p. Copy that ID to f; q is now free and the latest free index strictly advances. Repeat until u can be copied. Pin p to i, removing one eligible site and one requirement from every older suffix. Strict slack persists. Once all required IDs are secured, any unused sites can be reset to their first candidates. This reaches the same canonical assignment for a fixed frozen bijection, and the legal moves are reversible.

The four-step boundary example uses x=(1,2,3), operations 1×1, 1×1, 2−1, 1×1. With source vector (0,0,0,0,1,3,4,5), pinning ID 5 at site 6 displaces 4, initially ineligible at the latest free site 3. Copy 3 to site 3, then 4 to site 5, then 5 to site 6. All three transitions are legal single-site changes. (These examples use zero-based site and source IDs.)

**A simpler special case.** If every nonfinal register has a matching site in the immediately following instruction, preselect one such site each. Pin them in creation order: any displaced older register is already secured. Remaining sites can be reset independently. Thus there is one component. This applies to both styles in CG3. It explains why the conditional objective is a serious control; it is not an explanation by itself of any fitted score.

## Exact minimum of additional fixed pair scopes

Cut the frozen suffix at **every** tight index. Between consecutive cuts, the corresponding registers must fill exactly the same contiguous block of sites. These blocks of length b are indecomposable: each proper suffix within one has strict slack. Given all one-site scopes, the minimum number of additional fixed pair scopes which identify an arbitrary positive law is

`Σ_blocks (b−1)`.

**Sufficiency.** Take adjacent pairs in the ordered site list of each block (adjacent within this value block, not necessarily adjacent in the global transcript). Sort any block assignment to register-birth order by adjacent inversion swaps. When the earlier site currently carries the younger ID, the older ID is eligible there too; the younger stays eligible on moving later. Both swapped worlds are present in that two-site conditional slice. Combine with the one-site residual path.

**Necessity.** Even if arbitrary pair scopes are allowed, changing just one member of a frozen bijective block cannot preserve its multiset. A cross-block or block/free pair therefore cannot alter a frozen assignment. Within a block draw an edge for each chosen pair. If that site graph is disconnected, the multiset of IDs carried by every connected component is invariant. Yet some adjacent sites belong to different components and the sorted assignment can exchange their IDs: for every rank after the first, strict slack in its suffix lets it move one position earlier in the sorted order. These worlds cannot communicate. At least b−1 pair scopes are necessary for each block. Not every spanning tree suffices: for releases (0,0,1), the pairs (0,1),(0,2) miss connectivity although (0,1),(1,2) work.

**Minimal signed example.** x=(2,3,4), markers 2+2=4, 2×2=4, 4−4=0. The last sites must use both registers, in either order. Exactly two graphs. Every one-site conditional is deterministic and independent of relative masses, but changing the first physical input to 3 yields −3 versus 3: 2a−a² and a²−2a. The ordered final pair suffices. In the five-step block example three registers first create 4 by 1+3, 2+2, 2×2, followed by 4−4 and 4+0. All six permutations are frozen under single-site moves, with three distinct terminal functions. Deleting candidates to leave an even six-cycle permits only two worlds differing at three positions, defeating all two-site resampling. That deletion is deliberately **outside** scope.

## Stability is a different question

Let p,q be globally compatible, strictly positive probability laws on the same feasible support, with every allowed edge's conditional **log odds** differing by at most ε. If the update graph has diameter D, then log(p/q) has range at most L=Dε. This follows by adding the edge errors along a shortest path. With a disconnected graph it applies separately to normalized component laws, not the relative masses. For fixed free choices within the frozen blocks, the adjacent-swap graph distance equals Kendall distance: move the first desired ID left to its legal target, shifting others right, then recurse. Every swap fixes exactly one disagreement with the target. This gives diameter at most Σ b(b−1)/2 for that fixed-free slice. **It is not a bound for the full diameter in the presence of unpinned sites.**

Write a=min p/q and b=max p/q. Since E_q[p/q]=1, convexity of the positive part and its endpoint chord give TV ≤ (b−1)(1−a)/(b−a) when a<b, with zero in the constant case. Maximizing under b/a≤exp(L) gives TV ≤ tanh(L/4). For a fully flexible frozen block, D=binomial(size,2). Concentrate q at identity and reverse in odds exp(L/2):1 with arbitrarily small positive mass elsewhere, and let p be q tilted by exp(ε × inversion count). Each edge changes the log tilt by ε; in the limit the endpoint masses interchange, attaining the bound. This presumes actual globally compatible laws, not inconsistent local predictions.

**Absolute errors alone fail.** A register R and physical P are available at two sites with mandatory use of R. This is realized by x=(1,2,3), markers 1+2=3 and 3−3=0. The legal assignment path for the last sites is RP, RR, PR. Give these worlds weights (1,δ²,δ) versus (δ,δ²,1) for 0<δ<1. All one-site conditional probabilities differ by less than δ, yet total variation (1−δ)/(1+δ+δ²) tends to one. This is not a counterexample to the log-odds bound.

## Exhaustive checks and replay

The fixed [provenance family](../provenance-policy-r3/README.md) has 8,870 admitted rows and 59,621 graphs. Full one-edge BFS agrees with the formula: 8,577 connected and 293 two-component rows. Of the latter, 172 have more than one terminal polynomial, 112 can change terminal polynomial at fixed free choices, and 50 differ in the distribution of terminal polynomials when uniformly weighting graphs within each component. These are distinct questions. A tight block can be completely forced; 7,936 rows have some frozen site. In 7,804 rows at least one value group has no matching physical source. The finite scope check evaluated 13,265 scope sets through each row's optimum: exactly one extra fixed pair needed on 293 rows, none on the others. All 10,752 CG3 contexts have a single one-site component by immediate-successor pins; the code exercised 21,504 complete sample paths, not all exponentially many concrete CG3 worlds.

The abstract stress case considers every length n=1,…,5 nondecreasing sequence of zero-based earliest eligible positions r_i satisfying 0≤r_i≤i. Each register must occupy one site. For each release vector enumerate all feasible permutations in lexicographic order, and every subset of the n choose 2 possible pair scopes. This includes abstract patterns **not asserted realizable** within the bounded arithmetic chart. All 64 release patterns, 1,069 permutations, 43,949 subsets and 51,973 ordered distances passed. At ε=ln 4 the rational tilt examples approach the TV bound within 10⁻⁸. The ordered compact ASCII JSONL stream [release, legal permutations] with final LF has SHA-256 `0e6e9be30140d0d629c8bf8f0b42e0eaac616f3579cedd2921f31e3d916b36a9`.

This is a separate theorem and verification package, not a learning experiment. CPython 3.12.16, standard library, assertions enabled. Exact synthetic generation only. No private files or external author samples. Three previously byte-verified inputs are regenerated, not replaced: the labels from [provenance-policy-r3](../provenance-policy-r3/README.md) and both synthetic files from [cg3-r3](../cg3-r3/README.md). The generator and ordered digest assertions preserve the same membership, seed, masks and scope; no fresh split. The component and scope scripts explicitly verify digests before interpreting any data.

```sh
set -eu
sha256sum -c SHA256SUMS
d=$(mktemp -d)
mkdir "$d/d12xa3_public"
cp ../attachment-identifiability-r2/d12xar_attachment_core.py "$d/d12xa3_public/"
cp ../provenance-policy-r3/d12xa3_policy.py ../provenance-policy-r3/d12xa3_family.py ../provenance-policy-r3/d12xa3_material.py "$d/"
cp ../cg3-r3/d12xa3_cgdata.py "$d/"
cp d12xa3_*.py "$d/"
cd "$d"
python3 -B d12xa3_material.py --threads 1 --out material.json
python3 -B d12xa3_cgdata.py --threads 1 --out data.json
python3 -B d12xa3_components.py --threads 1 --out components.json --labeled material.labeled.jsonl --train data.train.jsonl --held data.held.jsonl
python3 -B d12xa3_boundaries.py --threads 1 --out boundaries.json
python3 -B d12xa3_swap.py --threads 1 --out swap.json --labeled material.labeled.jsonl
sha256sum components.json boundaries.json swap.json
```

The expected verification outputs are included alongside the source. Independent checks: all-subset Hall sets, compatible matchings and one-edge union-find, SHA-256 `9352e701f2ee71dc34aaaefd58c5f223d1bbc329bf246239c697613f689c9946` (v2 corrected a reference checker that included older IDs merely intersecting a tight block); separate release profiles, minimum scopes, distances and odds controls, SHA-256 `214c80bbc7b90a2e5c04f2dcdae0d2c5553f2d92e00ef06602e0947a39472a42`. Frozen data and component script were unchanged.
