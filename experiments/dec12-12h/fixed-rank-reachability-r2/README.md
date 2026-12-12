# Reachability of a ranked integer program

Two exact, finite checks for the three-slot chart. They localize mistakes in a **fixed ranking**, not improve or certify language understanding. No deployment changes.

**Result on the archived diagnostic.** With ranks fixed, the correct signed partial function could never win for 204/390 prompts under any distinct positive inputs. Only 7 of 211 point errors could be changed to the right function by changing numbers alone. This is an oracle upper bound on a particular mechanism, **not** a proposed edit to prompts or a reason to drop the legality check. An earlier 81/409 impossibility result concerns a different intervention, described below.

## Reproduce

Python 3.10+ standard library, no data, network or weights. From this directory:

```sh
python3 -B -m unittest -v test_d12xar_least test_d12xar_orbit_chart
python3 -B -c 'import d12xar_least as L; print(list(zip(L.K.UNIQUE,L.basis())))'
```

The nine tests exercise synthetic witnesses, first ties, disabled paths, integer poles, score order, group membership, six-digit caps and adversarial lower bounds. The proofs, not successful search up to any cutoff, establish completeness. Archived model results are summarized in `summary.json`; the commands do **not** regenerate any forecasts.

Each path is a tuple (i,j,k,u,v), a permutation of physical slots 0,1,2 and two operation codes. First evaluate i op j with u = 0,1,2,3 for +,−,×,÷. Then combine the result with k using v = 0..3; v = 4 or 5 performs k minus or divided by the intermediate. This gives 144 paths. Every division is exact over integers, with a nonzero divisor. Signed intermediate and final answers are allowed. A path with any undefined stage is ineligible. The first maximum score among eligible paths wins. Scores must be finite; an optional None disables a path. If no enabled path is legal, the no-winner outcome is recorded. These results do not extend automatically to gold-conditioned reranking, multi-model legality-renormalized probability averages, final nonnegative filtering, or number-dependent ranking.

## A. Least witnesses for arbitrary positive distinct values

For fixed ranking, `d12xar_least.outcomes(scores)` returns every possible winning path index and one witness for each. The proof covers all pairwise-distinct positive integer assignments, including the actual magnitude bound 999,999; it works for any common inclusive cap at least 22. **It does not say that those assignments make sense for a real story.** Slots are distinct, not necessarily ordered.

### 1. Classify domains and prove necessary implications

Write x,y,z for three distinct slots. A non-dividing final step introduces no new exactness condition. Sequential (x/y)/z is defined iff yz divides x. For z/(x/y), the first quotient must be integral and the second must divide exactly; equivalently y divides x AND x divides yz. No cancellation removes either condition. For sums and differences, the sign of the divisor does not change divisibility. This yields 31 domain predicates:

| Predicate | Count | Extra implications, besides itself and the always-active domain |
| --- | ---: | --- |
| Always active | 1 | none |
| x divides y | 6 | x divides yz |
| z divides x+y or x−y | 6 | none |
| x+y or x−y divides z | 6 | none |
| x divides yz | 3 | none |
| xy divides z | 3 | x divides z; y divides z; and their implications |
| y divides x AND x divides yz | 6 | both components and their implications |

These consequences follow by multiplication, projection from a product divisor and conjunction. They do not use the false converse that divisibility by a product follows from divisibility by each factor. The construction never requires that any nonzero denominator be positive if the formula is signed.

### 2. Simultaneous witnesses prove completeness

Fix a domain D and its proved consequence set C(D). Make D legal while **simultaneously** making every domain outside C(D) illegal. Pairwise non-implication alone would not suffice. The following triples work up to permutation:

| D | Values (x,y,z) |
| --- | --- |
| Always | 4,6,11 |
| x divides y | 2,4,7 |
| z divides x+y | 5,9,7 |
| z divides x−y | 5,11,3 |
| x+y divides z | 4,7,22 |
| x−y divides z | 7,8,10 |
| x divides yz | 6,4,9 |
| xy divides z | 2,5,20 |
| y divides x AND x divides yz | 6,3,8 |

The executable checker compares **all 144 paths** at all 31 permuted representatives to the predicted sets, once via divisibility and once by evaluating the actual signed arithmetic. It also verifies that the 31 sets are distinct. Every missing implication now has a concrete counterexample. The complete relation has 97 of 961 domain pairs or 10,818 of 20,736 ordered path pairs. The earlier sufficient implication rules covered 10,650 path pairs; the extra pairs do not invalidate previous sufficient certificates.

### 3. Reachability and lower bound

If path i wins anywhere, its domain D is legal there. All paths implied by D are legal there too. At D's witness no other domains are legal; therefore i still wins, including first-index ties. Conversely winning at that witness proves attainability. A path is blocked iff an earlier path in the score/index ordering has domain in C(D). If no path wins at some input, no always-active path is enabled, so the witness of the always-active domain reproduces this too. A bad *alias* cannot be counted as a missed function unless all representatives of the target class lose.

For any D, rank all paths outside C(D) first, a chosen D-path second, then all remaining paths. The chosen path can win only when the legal set equals C(D). It does win at its own witness. These 31 required sets are distinct and no point realizes two of them. Thus 31 inputs are **necessary and sufficient for a single fixed universal suite** recovering all attainable path indices for arbitrary rankings. This is not a lower bound for a known single ranking, adaptive reasoning from source code or numerical coincidence testing.

### Frozen TRAIN application

Exact target means equality of signed partial functions, including definedness, not simply a numerical match. Per prompt, the positions of the three masked slots and one saved score vector are fixed. Target correctness is considered on gold-admissible positive-distinct values within [1,999999]. Since an exact target alias can win only where the target itself is defined, ordinary reachability suffices for the existential test. It does **not** suffice for the universal conditional test: for that we retain the separate co-legality certificate, checking each better wrong competitor against the target domain. For example, if a/b+c outranks (a+b)/c, the least witness for the latter need not make the former legal. At (4,2,6) both are legal, so the former wins 8 to 1. Restricting just the 31 witnesses to those where a target is legal would miss such failures.

| Result | Rows |
| --- | ---: |
| Correct at every target-admissible point | 156 |
| Sometimes correct, right at original point | 23 |
| Sometimes correct, wrong at original point | 7 |
| Never correct | 204 |
| Total | 390 |

The original point count is 179; the maximum attainable by any value substitution, independently per row, is 186. Only 112 are correct everywhere even without restricting to target-defined inputs. In 258 rows the winning path is unique across the entire input domain, which does not imply it is right. Of the 204 unreachable targets, the highest-priority guaranteed blocker for the best target alias has the same domain in 125 cases, an always-active different domain in 72, and another strict implication in seven. Even ignoring the target's integer-domain distinction, 197 rows cannot attain its rational map.

**Why this does not compare to 81/409.** The five-component simplex diagnostic fixed each observed input and varied nonnegative normalized mixing weights, with first ties; 81 of 409 had no feasible mixture. Here the saved scores are fixed and the values vary on a 390-row subset. These are different intervention axes and denominators, not a regression or improvement. Neither result establishes that the original assignment of numeric roles from language was correct.

## B. Complete partitions along a measured-unit orbit

This extends the five-map [measurement study](../measurement-profile-r2/) to competition among all 144 paths. Assume a supplied interpretation with continuous target a·b/c; b and c are measured in one common scalable unit, and a's output unit is held fixed. The language model is **not** given the target. Start from positive integer display (a,b,c) with each magnitude at most 999,999. Set r=b/gcd(b,c), s=c/gcd(b,c). All coherent positive rational conversions leaving integral displayed inputs give (a,tr,ts) with t a positive integer, and conversely. The target value is a·r/s. Most abstract t need not correspond to named units. This theorem does not license fractional batches, pooling or hidden truncation.

Call `partition(a,b,c)` in `d12xar_orbit_chart.py`, then `.rows(scores, cap=999999, distinct=True)`. If supplied paths refer to a different slot order, transport the slot indices to (a,b,c) **without sorting the path list or scores**. By default the mathematical orbit is unbounded and includes repeated displayed magnitudes. A row is one cell witness, the winning path index (or None), and whether the chosen value equals the target. Returned cells do not represent equally likely events.

### 1. Every exact domain is finite or all multiples of a divisor of a

* For monomials, d·t^f divides n·t^e with d,n integer and e,f in {0,1,2}. Zero divisor: never. Zero dividend with nonzero divisor: always. For equal exponents test d divides n. If e<f require d divides n and enumerate positive t with t^(f−e) dividing |n/d|. If e>f put m=|d|/gcd(d,n); require m divides t^(e−f). For exponent difference 1 this means multiples of m; for 2 the period has each prime exponent rounded up after halving its exponent in m. With exactly one unscaled leaf the only positive-excess cases have constant denominator a; therefore every such period divides a.
* If both added or subtracted leaves are scaled, the result is a single monomial (possibly zero). Otherwise the intermediate is c₀+h·t with |c₀|=a, h nonzero, and remaining leaf z·t. If z·t divides c₀+h·t then t divides a. If c₀+h·t divides z·t, it divides z·c₀. Enumerate signed nonzero divisors of a·z by distributing prime factors between a and z, solve for positive integer t, and **recheck the original divisibility condition**. A zero intermediate divisor is never legal.
* Sequential and reverse nested divisions use the exact prerequisites in A. Intersections of finite sets stay finite; intersections of multiples use lcm and the resulting period still divides a.

### 2. Numerical equality needs extra cells

Form the uncancelled numerator and denominator N(t), D(t) of each path, retaining all exact-domain predicates separately. Each varying leaf occurs once, so the cleared comparison s·N−a·r·D has degree at most two. Its coefficients follow exactly from evaluations at 0, 1, −1 without division. Single out every positive integral root of every nonidentity comparison; a cleared identity still requires exact legality. Equality along an entire orbit is not a full-function proof: when a·b=c, both a·b/c and c/(a·b) can be 1 at every coordinate.

### 3. Coverage, coincidences and bounds

Isolate finite legal points, comparison roots and displayed-value collisions t=a/r or a/s when integral. If r=s the scaled slots coincide everywhere. On the remaining points, membership in every periodic domain depends only on gcd(t,a), as all periods divide a. Numerical correctness of any winning path is fixed there too. Each divisor h of a has infinitely many representatives h+j·a before the finite exclusions. Find its least surviving member by scanning multiples of h with the required gcd. For an upper magnitude cap the least member fits iff the cell intersects the cap. The cap on displayed numbers does not describe arbitrary additional raw-string parser restrictions.

### Paired application

Seven previously reviewed TRAIN prompts and their seven named conversions supplied 14 **separate frozen rankings**. Changing a word can change scores. Within each ranking only the integral coordinate varies. There were 100 cell representatives per set of wordings, including ten per set with repeated displayed values. All 200 representatives fit the API bound; all 28,800 legality entries and first-path decisions matched the runtime, and the author's fixed-token logits were bit-identical across these representatives. A separate reviewer checked the archived rankings and arithmetic, not a second encoder run.

For each set of seven, three always select the intended rational map, one sometimes and three never. Strict target agreement everywhere holds for one per set. At the two observed coordinates, rational agreement fell from four to three, while full signed agreement fell from two to one. The all-orbit counts did not change when restricted to the six-digit cap or to distinct magnitudes only. Same selected function throughout (correct or not): five original and six converted. This is a small, deliberately selected diagnostic, not an independent benchmark or automatic measurement parser.
