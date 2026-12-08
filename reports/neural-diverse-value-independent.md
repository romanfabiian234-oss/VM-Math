# Independent 12-message probe for diverse value grounding

A second independently AI-authored set of eight well-posed count-and-price questions and four unspecified/contradictory ones, fixed before any predictions. Three positives repeat a relevant count in unrelated prose; report selection of the correct source span, not merely the identical number. Verify gold quantities and ordered answers in exact cents; preserve the original messages. Tests only; no threshold or model selection from these cases.

Compare literal supplied category anchors, opt-in regular singular/plural aliases of those callers' anchors, and aliases plus independent same-span agreement under anchor reversal. Aliases do not infer new entities, denominations or facts; they preserve original offsets and refuse overlapping forms. The optional nonnegative-integer count domain check stays fixed across all tracks. If all cases abstain, report zero exact positives, not high accuracy. The 12-case scope does not establish general language competence.

## Result

Exact-anchor positive answers (out of eight) limited vs diverse: **2→2** (seed 37), **3→3** (seed 83). The diverse arm's exact source-span counts were only **0** and **2**, so some same-value decisions used an unrelated occurrence. Regular alias expansion improved some rows and hurt others; alias+swap still admitted one invalid case for each seed-83 arm while declining some correct positives. With these 12 observations there is neither a consistent benefit from adding clause variety nor a robust validation policy. No use in training, no deployment and no broad word-problem accuracy claim.
