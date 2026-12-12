# Typed temporal identifiability, opt-in

This small standard-library module is a conditional mathematical helper, not a natural-language parser or a new VM-Math model. No defaults change. No corpus questions or private material are included.

If a person was age A at p years before now, their age at q years before now is A+p−q. The caller must explicitly supply nonnegative integer windows for p and q. An optional interval for p−q expresses a relation, not a relation inferred from equal numeral values.

```python
from d12xsr_temporal_domain import analyze
assert analyze(10, (3, 5), (3, 5))['answers'] == (8, 12)
assert analyze(10, (3, 5), (3, 5), difference=(0, 0))['answers'] == (10, 10)
assert analyze(10, (3, 5), (3, 5), difference=(2, 2))['answers'] == (12, 12)
```

A fixed **nonzero difference** can identify the answer without identifying either date or equating them. Conversely, coincident values at a single substitution do not justify a symbolic alias across a domain. Equal interval marginals do not imply equal variables.

## Exact scope

The reference age is an exact built-in integer. Elapsed-time windows and the optional difference window are exact two-element tuples of built-in integers; booleans are refused. Bounds are inclusive. `profile='age'` requires nonnegative reference and requested ages. `profile='signed'` leaves the requested affine value unrestricted. Both profiles still require nonnegative elapsed times. A nonintegral or uncertain source statement is outside this supplied type contract.

Results distinguish `unique`, `uncertain`, and `infeasible`, with attained minimum/maximum answers and endpoint witnesses. Infeasible means no world satisfies the **typed assumptions**, not that an unparsed English question has no possible reading. Count feasibility can narrow a domain; it is not an automatic correction to a source statement.

## Why the bounds are exact

For p∈[p0,p1] and q∈[q0,q1], every integer difference in [p0−q1,p1−q0] is attainable. For a proposed difference d, choose p=max(p0,q0+d) and q=p−d. Intersect this interval with the caller's difference constraint, and with d≥−A in the age profile. The requested values are exactly A plus this interval. Empty intersection is infeasible; a singleton identifies one answer.

## Reproduce

From this directory, with Python 3.12 and assertions enabled:

```sh
python -B d12xsr_temporal_domain_test.py --threads 1 --out fresh-verification.json
```

The output path must not already exist. `--threads` is a compatibility argument; the test is single-process standard-library enumeration. The independent verifier enumerates 120,600 interval/profile/constraint cases and 656,600 worlds, plus seven explicit semantic controls and six malformed inputs. It checks attained endpoints, contiguity, and statuses. `verification.json` records the measured run and source hash; this is arithmetic correctness conditional on the input contract, not language accuracy or a prevalence estimate.
