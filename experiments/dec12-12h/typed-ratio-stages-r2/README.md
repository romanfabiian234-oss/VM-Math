# Preserve stages when interpreting a typed ratio

This is a regression package for the **unchanged** existing typed-ratio helper, not a new solver, text router, model improvement or default change. The caller supplies the expression, intent, units, stage boundaries and physical preconditions.

## Two different hazards

1. **Canceling a prerequisite.** Half of 217 whole resources is not an exact whole count. Flattening the subsequent maximum count into `floor(217/30)` still returns 7. That final integer does not validate the earlier half-count. With an explicitly required whole intermediate, call `EXACT` first and continue only on its successful result. Equal distribution of whole items similarly carries a divisibility prerequisite even if a final total simplifies algebraically.
2. **Moving a rounding node.** Pooling 3 batches requiring 13 units each, with 4 units per purchased container, requires `ceil(39/4)=10` containers. Buying independently for each batch while discarding leftovers requires `3*ceil(13/4)=12`. Neither is universally correct: the reuse/batching policy is a semantic condition.

Continuous material, time or money quantities may have fractional intermediates. Do not impose whole-count exactness on those just because their observed final answer happens to be an integer. Money granularity must be expressed in the correct unit: a ceiling in cents is not a ceiling in dollars. A daily minimum also requires a stated schedule/constant-payment policy.

## Uncertainty is not repaired by arithmetic

The helper already offers `EXACT`, `MAX_WHOLE`, `REQUIRED_WHOLE`, `CONTINUOUS` and `UNKNOWN`. It cannot determine missing geometry, a payment schedule, parallel-work productivity, what a unit refers to, or where a rounding node belongs. Equal physical dimensions do not establish identity of the measured substance or target. These are calling preconditions, not new inferred rules.

The motivating read-only review used 16 preselected public TRAIN questions across fixed lexical strata. Independent observers sealed their interpretations before reading teacher rationale. Point answers were consistent under the teachers' assumptions, but words such as “full,” “required” and “equally” were not reliable intent labels. This was an exposed development audit, not a held test, corpus error rate or language benchmark. No raw questions, observer records or model weights are included here; no labels were changed.

## Reproduce

Keep both Python files in one directory, use Python 3.12 and the standard library:

```sh
python -B -m unittest -v test_ratio_stage_composition
```

Seven tests include 2,250 odd-half prerequisite controls, 6,000 valid half-then-floor agreements, and 1,400 batching comparisons of which 728 differ by rounding placement. These are constructed arithmetic properties, not model accuracy or measured false refusals. The helper source is identical to the prior ratio package; no extension was needed.
