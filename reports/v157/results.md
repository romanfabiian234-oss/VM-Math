# V157–V158: provenance with identical number count and order

Each of 48 quadruples has exactly the same numbers in the same order. Only
the stated roles change. Two families use terms supported by the predeclared
clause parser; two use synonyms or negations it was not designed to resolve.
No new training; V154 weights were verified by digest.

| Arm | Exact slots / 192 | Correct branch / 192 | Entire quadruple / 48 |
| --- | ---: | ---: | ---: |
| Frozen position/count, both seeds | 12 | 48 | 0 |
| Frozen number-local, seed 37 | 68 | 71 | 0 |
| Frozen number-local, seed 83 | 63 | 66 | 0 |
| Narrow clause grammar | 144 | 144 | 24 |

The grammar solved all 96 rows on explicitly supported terms, but only
48/96 with synonyms/negations. All 48 in the latter subtotal were cases
that required abstention; zero of the 48 cases with a valid current value
were solved in those two families. This is direct evidence of over-abstention
on this constructed shift, not evidence of broad language understanding.
The neural arms never solved a whole quadruple. No default changed.

Ready-to-start 0.062 s; evaluation-to-diagnostic 0.011 s. The prior
77.51 s compute-free interval included analysis and preparation of this
separate proposal. CPU only, peak 211 MiB in this series.
Next: train a clause-status model with explicit polarity, correction and
quote scope while controlling candidate count; compare against an equally
sized lexical pooling control on new lexical and structural families.
