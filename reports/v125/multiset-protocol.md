# V128: joint multiset, not another order-only change
V127 found at most two errors per seed repaired by permuting already predicted
operands, versus at least 74 incorrect operand multisets under oracle sourcing
and correct operation structure. Test a learned score over 20 unordered
combinations (with repetition) plus separate scores for the allowed orders,
matching cohort and the 320-step budget. This adds parameters, so any gain
is not evidence for equal-size architectural superiority. Fold 0 diagnostic
only. Do not scale unless both seeds gain >=3 whole answers over V124 and do
not reduce held oracle coverage (which is fixed by design).
