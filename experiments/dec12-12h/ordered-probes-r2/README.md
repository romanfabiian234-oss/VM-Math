# Nine fixed probes, five response symbols

For one unknown member of the ordered, exact-integer three-slot chart:

* **Nine** fixed probes are necessary and sufficient to correct any one substitution if each probe contains three distinct positive integers.
* On this particular nine-probe design **five** symbols are necessary and sufficient for deterministic pointwise recoding when arithmetic failure has its own symbol. One mapping works across all positions.
* If arbitrary signed inputs, zeros and repeats are allowed, this package proves bounds of **8 to 9**. No eight-probe construction is claimed.
* Arithmetic failure is evidence. Treating each undefined coordinate as missing loses clean uniqueness on 12 of the 80 functions.

These statements require the same function across all queries. They do not identify a natural-language intent, assess empirical noise or measure model accuracy.

## Reproduce

Run with Python's standard library and assertions enabled:

    python3 -B d12xar_ordered_code.py
    python3 -B d12xar_ordered_five.py

The first file also gives a preliminary parity lower bound of six; the algebra below strengthens this to eight for unrestricted probes. The [earlier rank-symbol protocol](../finite-rank-code-r2/) separated with six but needed 18 probes to correct one substitution in its signed/zero pool (9,600 substitutions). Different alphabet and domain: on **these nine** probes the prior rank projection collapses 28 function pairs. This is not a comparison of model performance.

## Grammar and positive construction

The 144 programs permute three slots, apply ordered +, −, × or exact ÷ to the first two, then combine the result with the third by those choices or reversed − or ÷. A zero divisor or nonintegral result is immediately undefined. Partial-function equality includes the domain and the full signed result on arbitrary signed input triples. The sufficient rewrites in `algebra` reorder + and × inputs, collect affine signs and triple products, and merge (a/b)/c with a/(bc) (both require nonzero bc dividing a). They give **at most** 80 classes. Distinct observed signatures give **at least** 80, so no inference of universal equality from a sample is needed.

A fixed code corrects any one substitution iff Hamming distance is at least three; otherwise radius-one balls overlap. Use the three cyclic rotations of each of (4,12,48), (2,4,24), (12,6,36). The sorted triples form divisibility chains, with largest number equal to, a strict multiple of, and a strict divisor of the product of the two smaller values respectively. All 3,160 class pairs differ at least three times; 54 are tight. The raw decoder checks 27,840 substitution representatives including one integer outside each coordinate's clean alphabet; any such integer has identical mismatch cost.

## Lower bounds

For each denominator i let j,k be the other two indices. All divisors must be **nonzero**, even for zero dividends. Each indicator denotes the definedness of the formula shown.

| Indicator | Condition | Formula |
|---|---|---|
| Bᵢ | xᵢ divides xⱼxₖ | (xⱼxₖ)/xᵢ |
| Pᵢⱼ, Pᵢₖ | xᵢ divides xⱼ (respectively xₖ) | (xⱼ/xᵢ)xₖ and its j,k swap |
| Qᵢⱼ, Qᵢₖ | Bᵢ and Pⱼᵢ (respectively Pₖᵢ) | xₖ/(xᵢ/xⱼ) and its j,k swap |
| Rᵢ | xⱼxₖ divides xᵢ | xᵢ/(xⱼxₖ) |

Within each group the six functions agree whenever co-defined. Even the reciprocal then agrees because two reciprocal integers must both be +1 or both −1. Thus distances equal the counts of definedness disagreements for these pairs.

On positive distinct inputs the two P formulas differ only when i has outdegree one in the strict divisibility order. The Q pair differs only for indegree one with Bᵢ true. Across all three i, at most two of these **six pairs** can disagree per probe. This follows by the empty, one-edge, fork and chain cases, or by the code's check of all 19 labelled strict partial orders. Each of six pairs needs three separations: at least nine probes.

For arbitrary signed inputs use the indicators as sets of query indices. Write bᵢ,pᵢⱼ,rᵢ for cardinalities and tᵢ = |Bᵢ ∩ Rᵢ|. Then Pⱼᵢ ⊆ Bⱼ and Rᵢ ⊆ Pⱼᵢ, including zero dividends. Also Qᵢⱼ = Bᵢ ∩ Pⱼᵢ so Qᵢⱼ ∩ Rᵢ = Bᵢ ∩ Rᵢ. Consequently

    3 ≤ bⱼ − pⱼᵢ,
    3 ≤ |Qᵢⱼ △ Rᵢ| ≤ pⱼᵢ − tᵢ,
    rᵢ ≤ n − bᵢ + tᵢ ≤ n − bᵢ + bⱼ − 6.

Summing around a directed cycle gives Σrᵢ ≤ 3(n−6). Two R formulas co-defined require the third variable ±1 and the other two nonzero and equal in magnitude, giving equal outputs. The three R pairs therefore need at least nine separations and have at most 2Σrᵢ. Thus Σrᵢ ≥5 and n≥8. Signed boundary regressions support, but do not replace, this proof.

## Pointwise encoding and failure modes

At probe (4,12,48), each pair in {−9, 1, 9, 15} occurs for two functions at raw distance exactly three. Merging it would destroy correction. The second verifier exhibits all six witnesses. Even an encoder specific to that position needs four defined symbols plus the reserved undefined symbol. A bounded search found one fixed map on all 92 clean values. Its explicit dictionary is the certificate; no search is needed to verify its minimum distance three (168 tight pairs).

Use `decode` for a tuple of nine raw responses. For compressed transmission apply `encode` elementwise and use `decode_symbols` on the result. The raw integer 4 encodes to 2; **code** 4 means arithmetic failure (`"undefined"`). None denotes no observation. Invalid symbols are rejected. Integers outside the clean union map to color 0, a fixed total extension. Corruption may disappear under this many-to-one map; this is not authentication.

Both decoders return status and all compatible alias groups. The compressed verifier checks all 2,880 one-symbol substitutions and all 2,880 pairs of known erasures. Either is correctable alone. One substitution plus one erasure can be ambiguous; two substitutions may identify the wrong unique function under an incorrect one-error assumption. There is no soft confidence measure. Bounds concern fixed, nonadaptive queries and deterministic pointwise recoding, not joint or adaptive encodings.

