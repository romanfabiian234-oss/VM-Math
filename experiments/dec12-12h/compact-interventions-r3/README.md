# Bounded polynomial-origin intervention (synthetic diagnostic)

This is not a language model, a serving change, or a claim about natural data.
The exact catalogue is all 10,935 three-operation binary ASTs over three physical
variables with +, subtraction and multiplication, reuse allowed. It contains
1,010 distinct signed integer polynomial functions and 3,709 ordered-stage
function traces. No division, hidden constants, or stock/nonnegative-stage rule.

## Results and boundaries

* Degree <= 4 and integer coefficient l1 <= 4. The single positive world
  `(9, 9**5, 9**25)` separates every function and ordered-stage function.
  Radix-5 substitution injects exponent vectors; the leading nonzero term in a
  difference cannot be canceled because base 9 exceeds coefficient l1 bound 8.
* Every single positive world with maximum input <= 32 fails: repeated
  coordinates confuse a coordinate difference with zero; all 4,960 sorted
  distinct triples have explicit collision witnesses. Variable-permutation
  closure makes this exclusion exhaustive, including nonsorted worlds.
* Two worlds `(5,7,11)` and `(7,13,11)` distinguish all 1,010 final functions.
  Hence exactly TWO noiseless terminal queries are necessary and sufficient at
  fixed display bound 13, also any bound from 13 through 32. This does NOT prove
  the smallest possible amplitude with two worlds or any unrestricted lower bound.
* Minimum response-code Hamming distance is one. The two-world construction
  does not promise correction of one error or recovery from an arbitrary erasure.
* Equal polynomial/trace functions may have different syntactic origins. These
  probes cannot establish intended source bindings, linguistic meaning, or
  provenance. Exact division and common-legal-only stock observations invalidate
  the unrestricted polynomial assumptions. General Kronecker input bit length
  grows exponentially with variable count and degree; no practical scalability claim.

## Offline reproduction (Python standard library only)

Run from this directory, choosing fresh output paths:

```
python origin_catalogue.py --out /tmp/origin-report.json
python compact_certificate.py --out /tmp/compact.json
python replay_certificate.py --certificate /tmp/compact.certificate.json --out /tmp/replay.json
python -m unittest -v test_catalogue.py
```

`compact_certificate.py` deterministically recreates the complete synthetic input
certificate (catalogue keys, AST representatives and all lower-bound witnesses).
`reproduction.json` pins its exact byte length, SHA-256, enumeration order, source
hashes and observed environment. No random seed, masks, training or held split.
Only report timestamps and source-location-dependent runtime evidence vary.
`replay_certificate.py` imports NO discovery module: it independently enumerates
valid postfix words and univariate coefficient polynomials, then checks every
witness, variable permutation and construction. The materialized certificate is
not included here; store it only in approved private artifact storage. No corpus,
account data or model weights are needed or included.
