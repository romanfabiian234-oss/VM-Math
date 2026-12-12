# Nine probes are necessary even over unrestricted signed inputs

Addendum to the [positive nine-probe construction](README.md). This strengthens the earlier **8–9** bound to **exactly nine**. Scope: one fixed ordered program in the stated 144-program / 80-function grammar; arbitrary **nonadaptive** signed integer triples (including zeros, repeated values and repeated queries); one integer or explicit undefined symbol per response. An erasure is different from arithmetic failure. This theorem does not concern adaptive protocols, confidence scores or learned semantic accuracy.

Run with assertions enabled, Python standard library only:

    python3 -B d12xar_ordered_nine.py

The checker imports the hash-pinned `d12xar_ordered_eight.py`. It enumerates a necessary finite relaxation, not a bounded sample of integers. The final obstruction uses elementary integer inequalities proved below. All 24 intermediate masks are stored in the aggregate. None is assumed realizable.

## 1. Necessary constraints

Suppose eight coordinates achieve distance at least three; fewer could be padded to eight. Use masks over these coordinates. For each permutation (i,j,k) of the three variable indices define

    B_i  : x_i != 0 and x_i divides x_j x_k
    P_ij : x_i != 0 and x_i divides x_j
    Q_ij : B_i and P_ji
    R_i  : x_j x_k != 0 and x_j x_k divides x_i.

They are the domains of (x_j x_k)/x_i, (x_j/x_i)x_k, x_k/(x_i/x_j), and x_i/(x_j x_k), respectively. The last is allowed as a reversed division. Within a fixed i, B_i, P_ij, P_ik, Q_ij, Q_ik and R_i denote six different functions (see the 80-class code). The first five agree where jointly defined; where any of them coexists with the last, both values must be ±1 and equal, since they are reciprocal integers. Hence every pair of these six masks must have XOR weight ≥3. Co-defined R_i and R_j also agree: all inputs are nonzero and both quotients are integers with product 1/x_k², forcing |x_k|=1 and product 1. These are signed output equalities, not just magnitude tests.

Write b_i, p_ij, r_i for weights of B_i, P_ij, R_i and t_i for the weight of B_i AND R_i. By the [cardinality argument](README.md), 6≤b_i≤8, 0≤t_i≤b_j−6 for each j≠i, and 5≤Σr_i≤6. Each P_ij contains R_j and is contained in B_i. Moreover (x_j/x_i)+x_k and (x_j/x_i)−x_k differ exactly on P_ij with x_k≠0. Thus p_ij≥3 and **every** coordinate of any weight-three P_ij has nonzero third variable. This follows even if zero dividends are permitted.

The P arrows are transitive: a divisor serving as the second arrow's divisor cannot be zero. Mutual arrows i↔j force nonzero equal magnitudes, which force R_i and R_j to have identical membership on that coordinate, including when x_k=0. This implication is about domain membership only.

## 2. Why the finite scan is exhaustive

* Relabel the three variables in nondecreasing lexicographic order of (b_i,r_i,t_i). All directed variable permutations occur in the grammar. `counts` tries all triples satisfying the displayed bounds, local intersection sizes, b_i+r_i−2t_i≥3 and r_i+r_j≥3. There are nine. Equal counts impose no other symmetry restriction.
* Each index has four possible local states: neither, B only, R only, both. Their multiplicities are 8−b−r+t, b−t, r−t, t. `profiles` lists all placements, sorting coordinates lexicographically by the three local states. The first variable's state vector can be sorted; the second sorts only within its ties, then the third within ties of both. Hamming distance ignores coordinate order. Enforcing all R-pair distances leaves 15 profiles.
* For each unordered pair, `blocks` exhausts 0…255 masks for the two P directions independently, keeping the inclusions, weights, mutual-arrow condition and local XOR lower bounds. It derives Q masks, never guesses them. Nine profiles have nonempty blocks on every edge.
* Join the three blocks along (0,1),(1,2),(2,0). `compatible` checks all remaining local XOR distances among the P and Q masks at the shared index. This leaves 23,284 assignments. `transitive` checks each of the six directed two-edge implications, leaving **24**. There is no numerical value bound, stopping heuristic or assumption that every Boolean assignment comes from integers.

## 3. The last 24 cases are impossible

In every surviving pattern, R_0 has weight one; P_10 and P_20 each have weight three. Consider the programs

    S = x_0/(x_1 + x_2)
    D = x_0/(x_1 − x_2)
    D' = x_0/(x_2 − x_1).

D and D' have identical domains and opposite values. To reach distance three, D needs at least three nonzero defined values. S must have at least two defined values or it cannot differ from R_0 on three coordinates. Counting S and D separately, their **combined domain weight is at least five**.

The checker verifies the following row shapes for every survivor.

1. Three coordinates have all B flags and only one mutual P pair. Thus all variables are nonzero, two have equal magnitudes m and the remaining magnitude n is incomparable by divisibility. On two coordinates the equal pair contains index 0. One of the two denominator magnitudes is then m+n>m=|x_0|; at most one program is defined on each. On the third coordinate the equal pair is (1,2), giving denominator magnitudes 0 and 2m. Neither divides the remaining n by incomparability. **At most two contributions.**
2. On one coordinate R_0 holds, with 1↔2. One of the two denominators vanishes, irrespective of signs or x_0=0. **At most one contribution.**
3. On four coordinates only R_h holds for h in {1,2}. Write v for the other index in {1,2}. The P arrows are 0→h, v→h and exactly one of 0→v or v→0. Both low values are nonzero and have distinct magnitudes s<t.
   * If x_h≠0, write H=|x_h|. Then H is a positive multiple of st and H>t: equality would force a reverse arrow. If s=1 then t≥2 and H≥2t>1+t. If s≥2 then t≥3 and st>s+t. Hence H>s+t in both cases. By the reverse triangle inequality, both denominator magnitudes exceed |x_0|. This includes either sign and both units ±1.
   * If x_h=0, either program would require x_v dividing x_0. But P_v0 has weight three, so every such coordinate requires its third variable x_h nonzero, a contradiction.
   
   **No contributions.**

The combined weight is therefore ≤3, contradicting ≥5. No eight-coordinate design exists. The prior nine-positive construction already works on the unrestricted input domain, establishing optimality.

The original five-symbol lower bound applies to its **particular fixed nine coordinates** under deterministic pointwise encoding with a dedicated arithmetic-failure symbol; this proof does not optimize the alphabet over other designs.

## Receipts

The original package at commit `1d968642ae069a072cb4aedd04312b8d1c0b2970` established the scoped 8–9 result. This addendum closes that gap. `signed-nine.json` is the full standalone ordered-mask check (SHA-256 7409e2f71b1b195bc06e6efb130840cbd54538cdf7cee303e9d2957793e6d203). A second enumerator, not importing either enumeration function, independently recovered the identical 24 masks and additive exclusions (aggregate receipt SHA-256 c3bc1c5ba050cae9f008381d198042dad7ee67e04c861ee3d55d4a5478bc4868). It is an independent cross-check, not a required dependency.

