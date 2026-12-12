# How many reference questions would a complete oracle need?

Controlled combinatorics only. This is **not** a parser, benchmark of human answers, interaction with users, training improvement, or evidence that real sources will contain the information. A transcript already supplies every numeric result. The target is the *whole final function*, not its value at this one observation, and not the actual history of a named event.

## Frozen family

* Ten nondecreasing triples of physical observations from {1,2,3}. Positions stay distinct, including equal values. All ordered length-2 and length-3 transcripts of (+,−,×) with every observed stage result in {0,…,6}. Sources are physical occurrences or earlier registers; reuse is allowed; no constants. Every nonfinal register must feed a later operand, hence all are ancestors of the terminal. Repeated and unused physical inputs are allowed.
* This is an exhaustive **transcript** population, not weighted by the number of generators. Last step of a length-2 trace must use the first result. At length 3, if the middle instruction can use the first result, the last must use the middle result. If not, the last must take both earlier results, with multiplicity. These conditions are necessary and sufficient for some connected assignment. The separate attachment module then enumerates **all** connected assignments, not only chains.
* Of 13,435 transcripts, exclude 4,293 with one graph, 240 with >48, then 32 with >10 distinct nonconstant binary tests up to complement. 8,870 remain (520 at length 2, 8,350 at length 3), containing 59,621 graphs. Admission uses only the transcript and known syntax, not the true graph. Panel digest in generator order: `910d3b71ca40ee8ba5fc34f4b6aa9b1ce8db35d422ae482e4cf925ee81092e81`.
* A graph is one complete ordered source assignment. On re-evaluation each physical variable can vary independently over all signed integers: no stock constraints, intermediate observations or division. Exact integer polynomial equality is necessary and sufficient on this infinite grid (induct on variables using the univariate root bound). 1,595 transcripts stop immediately despite multiple graphs. Among the remaining **7,275**, restricting queries to physical IDs alone cannot distinguish the target in 439; register IDs alone fail in 6,338. In 321 neither restricted family suffices. This means both **kinds** of question are necessary for some worst-case policy, not for every leaf.

## Questions and guarantees

A truthful, complete simulated oracle answers binary tests `q=(t,j)`: did the ordered operand t consume source j? Operand t=2s+side at zero-indexed step s; IDs 0,1,2 are physical and 3+s is the output of step s. No test depends on hidden truth until answered. Cost 1 for each question; separate sensitivity with registers costing 2. These are hypothetical units, not measured prices. There is no “unknown” or noise model.

Start with all compatible graphs W. Stop iff all labels agree. Otherwise minimize `cost(q) + max(V(yes), V(no))` over nonconstant tests. Each answer strictly shrinks W, so induction proves optimal worst-case cost. Exact graph identity as target is a distinct comparator. For optimal expected cost under a **uniform prior on graphs within one transcript** minimize `|W| cost(q) + T(yes) + T(no)` then divide T at root by its graph count. It is a separate optimum, not the mean of a chosen minimax tree. No uniform prior on terminal functions is implied.

Optimal fixed sets hit every pair of graphs with distinct labels using a test whose answers differ. The cover recurrence branches on every possible test hitting one unmet pair. Equal or complementary partitions are interchangeable; keep the cheapest for both exact objectives. The fixed comparator commits to paying for the entire set. A static ordering with branch-dependent skipping is not this fixed class. Greedy comparisons use all tests with stable lexicographic ties: first available, product of child cardinalities per cost, or number of cross-child pairs with different labels per cost.

| Prices P,R | adaptive optimum | best fixed | fixed worse | first | balance | disagreement | disagreement worse | identify graph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|1,1|18,182|18,975|627|19,450|18,745|18,222|40|21,567|
|1,2|19,391|19,741|184|20,216|20,216|19,559|93|23,500|

Costs are **sums of per-transcript worst cases** across all 8,870, not observed or pooled average questions. “Worse” counts strict losses against adaptive minimax, all among the 7,275 ambiguous cases. Graph identification charges even on the 1,595 immediate stops. On 414 *ambiguous* cases the graph optimum exceeds the terminal-function optimum in each regime. The simple disagreement rule leaves little aggregate room; no learned policy is warranted by this study. For the separate uniform-graph means, `d12xa3_opt.py` reports exact sums of per-case means by step count, as fractions. Divide by the applicable transcript count to average those means.

## Exact 3-vs-5 example

Take (a,b,c)=(1,1,2), transcript 1+2=3, 3−2=1, 1+1=2. The second register is z=(i+c)−c=i, where i is a or b. The last two operands are drawn from {a,b,z}, with at least one z. This gives 10 ordered graphs but only 2a, a+b, 2b as final functions.

Ask which physical 1 supplies i, then whether each last operand is the **other** physical 1. One yes gives a+b; otherwise 2i. Worst cost 3, graph-uniform mean 14/5. Depth 2 cannot suffice: after asking i, testing just one final side cannot exclude the other side carrying the other physical 1. After first testing either final side, the outcome consistent with that side being z leaves all three targets possible and one bit insufficient. This lower bound also applies at prices (1,2).

Any fixed set needs an initial test for i (compare z+z worlds). On **each** final side, one local test cannot suffice: with the opposite side z, testing only z leaves a vs b unresolved; testing only a leaves b vs z unresolved when i=a, and conversely. Hence 1+2+2=5, attained using only physical tests. Independent direct enumeration in `d12xa3_known.py` finds 0,0,0,0,0,18,21,8,1 sufficient subsets at sizes 0..8. Graph identity, in contrast, takes 4 adaptive unit-cost questions.

## Replay

Python 3.12, standard library; run with assertions enabled. Run from this directory. The one earlier module is [the published arithmetic attachment core](../attachment-identifiability-r2/d12xar_attachment_core.py) from commit `249fbd9e3cf6c152147a3e58d4d60e241671b5f7`; SHA checked before import. A fresh temporary copy keeps the original experiment bytes and import layout.

```sh
set -eu
d=$(mktemp -d)
mkdir "$d/d12xa3_public"
cp ../attachment-identifiability-r2/d12xar_attachment_core.py "$d/d12xa3_public/"
cp d12xa3_*.py "$d/"
cd "$d"
for part in policy family opt known; do
  python3 -B "d12xa3_$part.py" --threads 1 --out "$part.json"
done
```

Expected `opt.json` policy digest `a2af7c36f54dfd1a7d35a142fa4e7c4d64c60c0db65dbae0256454aaecf74b45`. The digest binds all numerical policy summaries (including both objectives and heuristics) in frozen generator order, not runtime timestamps. The report retains extremal examples, exact trees as nested [question,yes,no] with leaves as graph bitsets, and the fixed separating subsets. These scripts target the declared small bounded family only; they are not open-ended high-arity decoders.

## Exact dataset recipe and checksums

This package uses no external dataset. The earlier arithmetic module is pinned to the source commit above. All other generator, audit and example bytes are here. The environment was CPython 3.12.16, standard library only. There is no random seed, sampling, split, learned state, held data or hidden mask; all eligible transcripts in generator order are used. `d12xa3_material.py` materializes and then independently regenerates both byte streams from the same deterministic generator, comparing every line including line endings and EOF. This byte check is separate from independent validation of the mathematics. The two files are compact ASCII JSONL with a final LF; no metadata or timestamp in the data.

| File | Lines | Bytes | SHA-256 |
|---|---:|---:|---|
| material.inputs.jsonl | 8,870 | 367,340 | `910d3b71ca40ee8ba5fc34f4b6aa9b1ce8db35d422ae482e4cf925ee81092e81` |
| material.labeled.jsonl | 8,870 | 2,322,913 | `f3485d570f282f3d7afe0062ffc3d3a929ef38abd849ee3a3f91ef85f562fc57` |

The first contains [x, steps]; each step is [left value, operation (0 add, 1 subtract, 2 multiply), right value, result]. The second contains [x, steps, ordered graphs, corresponding terminal polynomials]. Each graph is a flat list of source IDs in operand order. Polynomials are sorted sparse [monomial, integer coefficient] pairs; monomials are lists of sorted variable indices with repetition.

The earlier family and optimizer streamed these same observations, pinning the input transcript digest. The labeled serialization and its byte replay were added afterward, before [the local intervention audit](INTERVENTIONS.md). To verify both files and the intervention audit, in the newly created replay directory after the commands above:

```sh
python3 -B d12xa3_material.py --threads 1 --out material.json
python3 -B d12xa3_effects.py --threads 1 --out effects.json --labeled material.labeled.jsonl
python3 -B d12xa3_examples.py --threads 1 --out examples.json
sha256sum material.*jsonl effects.json examples.json
```

The expected SHA-256 for `effects.json` is `20cd8cb25d50a76fed247da841c35c5e2541617ac4cc786fa3e00fdfc705ad33`; for `examples.json`, `e5ba1ad933c8ae78462d5faf94ae3c7a841f1b1a0e0894c5ff7779805f1948e9`. The four examples are literals in the examples module, not derived from a private file. The procedure refuses to overwrite a materialized dataset; use a fresh directory for every replay.

Independent graph-first generation and iterative policy check recovered both dataset hashes, all family counts, both exact minimax and fixed-set totals, and exact conditional expected cost sums (audit receipt SHA-256 `325cb051129cdd3a5fc04f6905a494cc9635005aa03b77e7e9b253a01c073f8e`). This does not attest language semantics or a human-question cost model.
