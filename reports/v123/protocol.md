# V123: neural full calculation plan
Group TAT-QA TRAIN by normalized table hash modulo 3 and hold fold 0 before
training fresh weights. Exclude held IDs reused in fit and normalized questions
in fit. Use strict verified table-only two-op traces, 5–128 numeric candidates,
nonpercent answers. Neural network selects two ops, bracket direction and three
physical references; a fraction evaluator grades the predicted plan (not
neural arithmetic). Compare learned rank, fixed overlap and oracle cells on
the same neural weights. Report all operands, strict plan, whole answer,
and oracle minus learned gap for both seeds. No generalization claim beyond
this grouped split, no scaling. Use another fold for confirmation only if
learned answers improve on overlap by >=3 in both seeds; otherwise identify
why oracle still fails before scaling.
