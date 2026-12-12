# Typed measurement coordinate orbits (experimental)

This is an arithmetic proof and replay for explicitly declared continuous quantities. It is not a language parser, learned-model improvement, or replacement for integer-stage VM-Math evaluation.

## Reproduce

Python standard library only:

```
python d12xsr_rational_unit_orbits.py --out result.json
```

The source uses no corpus, model, network, private paths, or previous report. JSON timestamps will differ. The recorded replay covered 36,400 positive coordinates (10,100 final-integral), and 334,880 rational unit changes leaving both input magnitudes integral. Four examples witness both directions of exact-domain change.

## Declaration and proof

Let the intended continuous value be `a*b/c`, with positive integer displayed magnitudes. `b,c` represent comparable measured quantities in the **same scalable unit**; the output's unit and numeric magnitude `a` remain fixed. A coordinate conversion multiplies both `b,c` by one positive rational `k`, and is considered only when both new displayed magnitudes remain integers.

Write `b=t*r`, `c=t*s`, where `r,s` are positive coprime integers. Every integer representation of this same ratio is `b'=t'*r`, `c'=t'*s` for positive integer `t'`. Indeed, if a rational factor times both coprime integers is integer, its denominator divides both and is one; conversely `k=t'/t` constructs every such coordinate.

The continuous value is `a*r/s`, invariant in `t`, and is integral iff `s|a`. For `A=a/s` when integral, the five exact-stage paths have these domains:

| Path | Exact-stage defined iff |
|---|---|
| `(a*b)/c` | `s|a` |
| `(a/c)*b` | `s|a` and `t|A` |
| `(b/c)*a` | `s=1` |
| `a/(c/b)` | `r=1` and `s|a` |
| `b/(c/a)` | `s|a` and `A|t` |

Every defined result equals the continuous value. If `s` does not divide `a`, all five exact-integer paths are undefined; that does **not** invalidate the declared continuous fractional value. For example `a=5,b=3,c=2` has continuous value `15/2` but no exact-integer execution.

Integer unit refinements restrict `t'=k*t` and yield one-way rate-first losses or inverse-rate gains. Rational coarsenings reverse these directions as well. Thus representation-dependent intermediate integrality is not a unit-invariant physical prerequisite.

## Nonapplicability and counterexamples

The declaration cannot be inferred from equal units or a coincident integer answer. It never grants permission to rescale a number of people, screens, whole packages, or discrete batches as though it were a measurement coordinate. If actual items must be indivisible, preserve those prerequisites.

Explicitly declared synthetic examples (not inferred source-prompt labels):

- Two screens, 3 hours available per screen, 2-hour indivisible films: `2*floor(3/2)=2` complete showings, not the pooled integer result `2*3/2=3`.
- Three indivisible 6-minute presentations within 10-minute periods: three periods, not `ceil(3*6/10)=2`.
- Three unjoinable 5-foot spools, 3 feet per necklace: three necklaces, not pooled `3*5/3=5`.
- Each whole dress consumes 2 square meters and 4 hours; 5 square meters available: two dresses require 8 hours, not the integer but physically different `4*5/2=10` hours.

The last example shows that a continuous **final** output does not waive a discrete **intermediate** prerequisite. These policies should be supplied explicitly and evaluated by the existing staged arithmetic module rather than a duplicate solver here. Pooling or splitting, if allowed, constitutes a different contract.

No original chart, labels, prospective panel, or default parser was changed. The bounded replay is a regression check; the universal result is the gcd/divisibility argument above, not a finite-search claim.
