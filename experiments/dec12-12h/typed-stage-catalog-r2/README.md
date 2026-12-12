# Typed indivisible-stage catalog coverage diagnostic

Experimental arithmetic diagnosis. No learned accuracy, deployment, source-label correction, or corpus prevalence is claimed.

## Explicit policy and scope

This fixture **declares** these inputs, rather than inferring them from English:

```
indivisible_items = true
equal_periods = true
no_carry_over = true
```

There are `n` student presentations, each taking `d` positive integer minutes, and each period lasts `p` positive integer minutes with `p >= d`. A presentation cannot split between periods. All periods have the same capacity. Under this declaration, each period holds `floor(p/d)` presentations, and the required count is `ceil(n/floor(p/d))`.

This formula is a diagnostic reference, not a new public arithmetic API. Use the existing `../typed-ratio-stages-r2/` module for caller-declared stage evaluation. For distinct coherent measurement-coordinate questions, see `../measurement-profile-r2/`. Neither equal time units nor a continuous final output can waive a true indivisible intermediate prerequisite.

## Fixed non-representability certificate

Three indivisible 6-minute presentations in equal 10-minute periods need **3 periods**: each period fits at most one. Pooled `ceil(3*6/10)=2` is insufficient under the declared no-carry-over policy.

The existing catalog uses each of three physical input leaves exactly once and two binary operations from exact signed `+,-,*,/`, with no implicit constants, reuse, floor, ceiling, or separate control flow. Any such tree has an inner pair and a remaining root leaf. There are six ordered leaf assignments, four inner operations, and six root codes (four ordinary plus reversed subtraction/division), giving 144 encoded programs. Reversed root addition and multiplication duplicate ordinary orientations. The test independently evaluates all 192 fully ordered syntax alternatives and verifies their output set agrees with the 144 encoded catalog.

At `(3,6,10)`, **none of these programs outputs 3**, even allowing negative intermediate results. The replay report lists all 144 program outputs. One missing correct output at one valid input proves that no member of this catalog implements the declared stage function on its entire domain. Even an omniscient per-input selector cannot choose a correct program at that point. This is an operator-coverage limitation, not merely a learned plan-selection failure.

## Divisible clean comparators and limits

When period duration is divisible by item duration and item count uses a whole number of periods, the multiply-first exact program does work:

- `(n,d,p)=(4,3,6)` gives 2 periods.
- `(8,3,12)` gives 2 periods.
- `(12,2,8)` gives 3 periods.

If only the first divisibility condition holds, a final partial period can still need ceiling: `(5,2,8)` needs 2, not the continuous `5/4`.

If presentations may split across boundaries, pooling is a **different valid policy** and the 2-period pooled answer may be correct. Unequal periods are also outside this fixture: two periods of 12 and 6 minutes fit three 6-minute presentations, while two periods of 9 minutes fit only two. The diagnostic does not assert that an arbitrary natural prompt establishes these policies.

## Reproduce

Python standard library only, no corpus or weights:

```
python -m unittest -v test_stage_catalog.py
python d12xsr_stage_catalog_capacity.py --out result.json
```

The regression has six tests including an independent ordered-tree evaluator, explicit-policy controls, divisible comparators, and unit-coordinate invariance. The recorded descriptive grid contained 952 positive distinct-input worlds, of which 513 had the correct typed answer absent from every program. Those are **finite synthetic coverage counts, not population or model accuracy**. The fixed fully enumerated certificate, not that proportion, establishes the non-representability result.
