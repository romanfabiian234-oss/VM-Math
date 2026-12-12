# Signed interactions are not exact-integer plans

**Result.** In the three-slot grammar, five fixed positive input triples
suffice to identify all 80 partial integer functions. Three fixed triples
cannot do it, so the minimum is 4 or 5. The three cyclic probes alone are
optimal for distinguishing the execution domains within a known rational
family. This is an interpreter regression test, not a language benchmark.
The attempted learned transfer failed its gate.

## Reproduce the arithmetic certificate

Keep these modules next to the natural-operator sources and dependencies
in NATURAL-OPERATORS.md. Run from that directory, with assertions enabled:

```sh
python -B d12xar_laurent_certificate.py
```

No source questions, private annotations, training or network access are
needed for the certificate. The checker uses both a Fraction evaluator
and the original signed executor, rejecting a noninteger first result even
if a later operation could cancel the denominator.

## What can be identified

The chart enumerates two binary actions on three distinct physical slots.
Each action is addition, subtraction, multiplication or exact division.
An observation on an **ordered**, pairwise distinct, positive integer
triple is one signed integer or *undefined*. It does not expose an
execution trace, reason for refusal or intermediate value. Equality is
equality of partial functions, not just final answers on shared domains.

The degree/sign code records, for each variable, its exponent direction
and list of incident term signs, and for each pair the sign of a monomial
containing both, or zero. For a binomial denominator, encode the reciprocal
as a Laurent polynomial and set a separate inversion flag. On this finite
grammar the code is in one-to-one correspondence with rational maps,
not with the domains of the integer programs.

| Available slots | Paths | Rational codes | Partial integer functions |
|---:|---:|---:|---:|
| 3 | 144 | 68 | 80 |
| 4 | 576 | 272 | 320 |
| 5 | 1440 | 680 | 800 |
| 6 | 2880 | 1360 | 1600 |

For three slots, 65 rational codes determine one exact function each.
Three others have five distinct domains each. For a fixed denominator
`c` the common value is `ab/c`. Its five forms are:

* `(a*b)/c`: requires `c | ab`.
* `(a/c)*b`: requires `c | a`.
* `(b/c)*a`: requires `c | b`.
* `a/(c/b)`: requires `b | c` and `c | ab`.
* `b/(c/a)`: requires `a | c` and `c | ab`.

Those conditions assume positive inputs. Each probe yields at most
two distinguishable outcomes within the family: undefined, or the
same rational value. Two probes cannot identify five cases even if
chosen adaptively. The cyclic ordered triples **(2,4,8), (4,8,2),
(8,2,4)** give five distinct definedness patterns within *each* of
the three families. Thus three suffice for this narrower task.

## Four or five fixed probes for the full chart

The first three triples yield 72 distinct response patterns in the full chart.
Add **(1,6,2), (2,1,6)**. The included checker verifies that the resulting
five signed responses per program give exactly 80 unique patterns and
agree with the full signed reference partition on all 144 paths.

Here is the lower bound for a **fixed, nonadaptive** list of three probes:

1. Each probe must have each input dividing the product of the other two.
   Otherwise all five programs of that denominator are undefined on the
   probe, leaving at most four patterns for that family from the other two.
2. The three programs `a/(bc)`, `b/(ac)`, `c/(ab)` must not have two
   identically undefined response vectors. At least two probes therefore
   support a product denominator: only the unique largest input can be
   divisible by the product of the two others. By step 1 the two positive
   quantities divide each other; that largest input equals the product.
3. For every ordered pair of distinct slots `i,j` with remaining slot
   `k`, distinguish `(xi/xj)-xk` from `xk-(xi/xj)`. These are six
   necessary pair tests. Each test requires `xj | xi` and `xi != xj*xk`.
   At most three tests can succeed on one positive distinct triple:
   at most one division direction per unordered pair. On either probe
   from step 2 the two quotients of the largest input are exactly the
   remaining variables. Both differences are zero, so those probes
   can each separate at most one pair.
4. That leaves at most 1 + 1 + 3 = 5 separations for six requirements.
   Contradiction. A bounded search did not resolve the four-probe case;
   search failure is not used as evidence of impossibility.

The lower bound concerns identification from signed values or undefined,
not from a richer oracle or an adaptive strategy for the full chart.

## Learning objective and controls

With path scores `z`, subtracting log of the exact alias count before
softmax gives one unit of mass per exact class when all its paths have the
same score. If k exact classes have identical design columns, they remain
tied for every weight vector. Their joint unnormalized mass is
`k*exp(z)`. Each has probability at most 1/k in this **unmasked training
objective**, so its loss is at least log(k), even with perfect language
features. The bound is tight per row: every path code selects seven
coordinates, so amplifying the seven coordinates of a requested pattern
leaves each distinct pattern behind by at least one increment. This does
not show that one shared network attains the bound jointly. On the three
training folds the 5-way multiplicity affected 42, 44, 44 rows. The
standalone reader does not resolve these ties. The fused chart can,
and the original exact signed execution checks still apply.

Reported studies use the same previously exposed 409 TRAIN cases, including
390 positive distinct triples for conditional stability. Exclude 22
unresolved affine examples from the **new training only**. This leaves 260/257/257 training rows per split;
the corresponding evaluation sizes are 134/140/135 from the original 409. No evaluation answer enters inference. Each
student has 27,434 parameters, 168 full-batch updates, and masked text
features. The fixed contribution is 0.80 times the within-prompt
standardized mean student logits added to the frozen nested logits,
then deterministic first legal path.

| Three seeds × three folds | Exact /409 | Stable /390 |
|---|---:|---:|
| Frozen nested scorer | 198 | 159 |
| Laurent factors, primary | 196 | 163 |
| Duplicate roles instead of links | 196 | 162 |
| Extra cues masked | 199 | 164 |
| Extra cues misbound | 198 | 159 |
| Labels shuffled within arity | 178 | 153 |
| Tree control | 203 | 171 |

The primary lost 12 correct cases and recovered 10. Its intended
nonaffine subgroup fell from 147 to 140 of 303. The initial tree result
did not recur on three new seeds: 198/166, below the fixed follow-up
screen of 203/167. Changing exact alias-count correction gave +1 exact
and -1 stable vs the uncorrected exact marginal. Training on exact
rather than rational-only targets gave +11/+5 corrected and +9/+7
uncorrected, descriptive only. No arm was promoted or tested externally.

The aggregate file distinguishes the 54 primary and 72 follow-up fits,
not independent questions. Code reproduces the algebra certificate and
includes the reader implementation. Reproducing the historical training
folds also requires private annotation exclusions and numerical states;
these are not distributed. No corpus text, prompts, weights or per-item
decisions are included.
