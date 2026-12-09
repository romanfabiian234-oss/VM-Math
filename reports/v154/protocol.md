# V154: extract observation and threshold before applying a condition

Prior: V151's correct answers used supplied roles and a computed difference.
Test whether learned number-local wording helps over an equal-size position/count
control when only raw text is provided. No weights inherited. Both arms get
the same detected numbers, positional features, data, steps and seed pairs.

- 1,000 training rows and 320 held rows; four fixed non-overlapping wording
  families in each split and a separate number range. Both mention orders,
  distractors, less/greater/equal, missing and conflicting observations.
- Primary: exact recovery of both slots; report all-ten grouped correctness,
  reversed order, abstentions, condition, and whole answer. The comparator and
  the possible whole outputs are fixed, so full output is not a neural
  arithmetic result. The held set is authored, not an external benchmark.
- Minimum exploratory gain: +24 exact-slot rows in both seeds. Automatically
  break down misses on either outcome before selecting any next fit. Do not
  promote on a positional control comparison alone.
- Alternative: explicit clause-role grammar vs a learned model on new
  relation wording. Evaluate only if the breakdown supports it; do not
  change this holdout or run additional fits against it.
