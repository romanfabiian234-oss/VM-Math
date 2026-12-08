# Broader source-clause families for whole-message value grounding

A frozen pointer architecture with explicit per-role null output is trained from scratch under two synthetic curricula. Identical architecture, shared vocabulary, per-item seed (same numeric values and names before dialect rendering), anchor/money lexer and 1,250 updates. The diverse arm changes only which independent count/price/receipt wording families can render the facts. Neither curriculum reads the author worksheets or independent probes. Numeric gold is a source-span target during training, not an answer hint to the decoder.

Freeze a fresh 280-example panel: known styles, unseen layouts, shorter paraphrases, alternate phrasing, and missing facts. Report exact source spans, exact rows/answers and abstention separately; choose broad rendering for the stated model only if both seeds improve new full traces by ≥10 points, reach ≥85% on that stratum, and do not materially reduce familiar correctness or increase missing-fact false accepts. Independent original authored probes are separate and will not select/checkpoint-adjust this model.

## Result: incremental cue gain, primary transfer/safety gate FAIL

Known 56/56 in both arms/seeds. Limited → diverse, out of 56: unseen layouts **15→28** and **13→9**; short paraphrases **46→56** and **56→56**; alternate phrasing **41→53** and **33→55**. Missing-fact false accepts worsened **19→24** and **15→28**. This is not a reliable general grounding improvement or a reason to loosen refusals. Keep all matched controls and optimizer state; do not change the default.
