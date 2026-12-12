# When the same number points to different things

**Research audit, not training or a new reader.** A marked arithmetic line
gives values, not necessarily the source of its operands. For example, if
two named amounts are both 5, then “5 minus 5” does not tell us which was
subtracted from which. Even knowing every unit does not generally settle
this: both a-b and b-a require the same units and agree at a=b.

## Reproduce the portable part

Python 3.12, standard library only, from this directory:

    python -B -m unittest -v test_d12xar_attachment.py

Ten tests use newly constructed numerical examples, including brute-force
link enumeration, a goal-only separation, a stage-only separation, a
one-way implication, zeros, repeated reads and divisions. The files do not
import a queue, trained state or dataset. The protected TRAIN audit is a
separate aggregate observation; its membership and private numerical
traces are not shipped, so these tests do **not** regenerate its counts.

## Arithmetic contract

A physical coordinate is identified by its occurrence index, not its value.
Supply 3–6 ordered unsigned inputs up to 999999 and 1–6 observed binary
steps (left value, opcode, right value, output); opcodes 0,1,2,3 mean
add, subtract, multiply, signed exact divide. The intake uses nonnegative
integers below 2^128 on each valid recorded line. For the mathematical
comparison the original input slots instead vary independently over all
signed integers. Each exact division requires a nonzero divisor and no
remainder. No claim about realistic interventions, inferred hidden constants,
nonnegative stock, observed intermediate values or a natural-language gold
answer follows from this abstraction.

Attachments(x, steps) gives every physical slot or strictly preceding
register with the operand's observed value. An assignment is feasible iff
all operand positions are bound and every pre-final register is consumed:
edges point forward, so every such node has a path to the final node.
Counting suffixes by (position, used set) gives a finite dynamic program.
A position/source pair is possible iff it occurs after a reachable prefix
with a feasible suffix. Only a singleton set is forced. A missing graph
never supplies a vacuous label. The alternate once=True profile forbids
repeated references to inputs **or** prior registers. Both profiles allow
unused physical inputs. Neither profile is inferred from the wording.

## What counts as the same terminal function

The intake keeps existing register obligations, even for a repeated term.
A witnessed value difference or just one undefined side separates two
partial functions. Matching on any finite grid never proves equality.
The initial rules use identical expression trees modulo commutation of
addition or multiplication, or equal full integer polynomials with no
divisions. A small shape annex checks exact guard preservation for the
three outstanding whole-parent comparisons; for example, (a/b)*b equals
a only on the retained b!=0 and b divides a domain.

The pairwise addendum assigns each live node an **uncancelled** integer
polynomial fraction (N,D) and accumulates a conjunction of guards. For
division of (a,b) by (c,d), inherit all prior conditions, append b*c!=0
and b*c divides a*d, and return (a*d,b*c). Sum, difference and product
use ordinary fraction arithmetic with the inherited domain. By induction
each denominator is nonzero and the value is integral under these guards.
A unit-coefficient monomial divisor contributes the nonzero requirement
for each of its variables even when it divides the numerator polynomial
identically. If D2 is a polynomial multiple of D1, D2!=0 and D2 divides N
imply D1!=0 and D1 divides N; only the implemented sufficient monomial
test is used. Any common monomial is stripped from a divisibility test
only after explicitly retaining nonzero for every factor. Integer
coefficients are preserved. Only equal guard keys together with identical
polynomial cross-products certify equality. Failure to certify is not
itself a proof of difference. The polynomial implementation has explicit
term/product caps. This proof concerns terminal value or undefined,
not failure reason, exact trajectory, rounding, or stock feasibility.

## What ideal dimensions could distinguish

Grant an integer unit exponent for **each physical input**, optionally
also the goal or all stages. A quantity may be dimensionless. Addition and
subtraction require equal exponents; multiplication adds them and division
subtracts them. Zero is not treated as a unit wildcard. Each stage exponent
is thus a linear form in input exponents under homogeneous equality rows.
A rival must satisfy its own input equations and agree on every observed
stage. Its allowed subspace contains the reference subspace iff every
such test row vanishes on a reference rational nullspace basis. Clearing
the columns to integer vectors gives a spanning set over Q, not necessarily
a saturated integer basis. This suffices because the input exponents are
free homogeneous variables. With partially given inputs integer completion
is a different question: 2u=v with fixed v=1 has a rational solution but
no integer solution. No total-unimodularity assumption is made.

There is even one simultaneous integral witness per reference. If the
cleared columns are b_j, choose R=2+max |row dot b_j| across all rival
tests. At sum R^j b_j any nonzero row projection gives a nonzero scalar:
after dividing out powers of R, its first nonzero coefficient is nonzero
modulo R. The zero-dimensional nullspace uses the zero vector. Consequently:

* All pairs are compatible somewhere (the all-dimensionless assignment).
* Equal annotated subspaces imply mutual indistinguishability. Strict
  inclusion obstructs just one direction.
* A reference is isolatable to one terminal behavior iff every unavoidable
  rival has that same partial function. Different references may require
  different assignments. A real unit system need not supply any of them.

## Observed aggregate, not a performance estimate

Only the previous A1 exclusion bucket of 479 conflicting-origin markers
was considered. The same locked official GSM8K TRAIN membership, reserve,
actor-pilot exclusion, unique stem and marker checks were retained. A
further 59 two-slot rows were removed; all 420 have identical 3–6 input
vectors under strict and legacy parsers. This structurally excludes the
historical two-visible universe, not a recovered per-record historical
membership proof. No official test, regrade, natural label or fit.

| Contract | No graph | One graph | Many graphs | Single signed behavior | Distinct behaviors |
|---|---:|---:|---:|---:|---:|
| Reuse | 162 | 39 | 219 | 43 | 215 |
| Read once | 234 | 21 | 165 | 84 | 102 |

There were 1,715 and 448 assignments respectively; the largest single
support was 189 and 24, below the 4,096 enumeration cap. Under reuse,
159 had a source-less operand and 3 further cases failed joint liveness.
Of 219 ambiguous graphs, 165 had a fixed register map but only 6 a fixed
physical map. In 88 at least one marked operation retained a fixed ordered
pair of distinct physical operands. This is a conditional arithmetic fact,
not evidence that the marked operation or its event referents are right.
Simply requiring no repeated reads would produce apparently unique
behavior on 61 parents where reuse actually permits different values.

For the **215** reuse parents with proved full-function disagreement:

| Ideal observation | Some reference isolatable to one function | Every reference individually isolatable to one function | Every reference individually isolatable to one graph |
|---|---:|---:|---:|
| No dimensions | 0 | 0 | 0 |
| Physical | 138 | 69 | 51 |
| Physical + goal | 213 | 162 | 107 |
| Physical + all stages | 214 | 171 | 134 |

Even perfect ideal all-stage annotations leave at least one reference
unresolvable to a single signed behavior in 44 of these 215 parents. In
one such parent no reference is isolatable. Across 258 nonempty parents,
2,860 of 44,472 within-parent unordered pairs have equal all-stage
subspaces; 2,031 of those differ in signed terminal behavior. The largest
constructed exponent magnitude was 1,024. These are conditional upper
bounds, not observed units, semantic error rates, attainable parser scores
or a proposal to change the accepted pool.

The aggregate receipt keeps the chronology: 3 unresolved parent/contract
cases initially, then the shape annex; 68 unresolved pairwise comparisons,
then 66 proved equal by the first guard rule and 2 by guarded cancellation.
All 1,235 equal and 43,237 distinct pairwise comparisons are accounted
for. The earlier unknown counts are historical, not extra rows.

