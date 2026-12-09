# V149–V150: quotes and conditional requests
Frozen V145 role classifier evaluated with and without a small explicit scope
filter. Each variant computes a ratio from supplied operands, then models
presentation only. Both seeds: **40/44 exact pairs** with filter vs **20/44**
without. Total numeric output **80/88** vs **40/88**. In quoted distractors:
24/24 vs 0/24; in hypothetical distractors: 16/24 vs 0/24; active quotations
remained 16/16, direct questions stayed 24/24. This met the fixed pilot gate.
However, the filter uses format-specific regular expressions, and all
templates are authored here; no larger-model accuracy, learned speech scope,
external validation or readiness for default deployment is established.
Eight conditional cases still fail per seed. Next use held scenarios where
conditions can be true, false, or underspecified; blanket suppression of
conditional clauses cannot succeed. Evaluate branch choice and evidence
selection separately from exact arithmetic.

The genuine V149 stage started after prepared submission in 0.114 seconds;
the follow-up diagnostic started after 0.010 seconds. Happy-path queue
drained after V150; after last observed completion of the previous session,
924.61 seconds elapsed before the start (including gap, wake and preparation).
Dots quota reading absent; no change to experimental accuracy thresholds.
[Protocol](protocol.md) · [Queue journal](queue.jsonl) · [Exact metrics](v149-frozen-format-speech-scope.json).
