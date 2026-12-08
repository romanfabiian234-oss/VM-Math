# True subword cues versus opaque spelling controls

Previously, permuting clauses solved new structures only when relation words were familiar. Train matched networks from scratch on short, controlled bookkeeping notices with supplied two-entity anchors. Both receive the same word-word-ID dropout, quantity masking, clause order, role targets, shape, initialization and 1,050 updates; only the extra character channel changes (true shared n-grams or stable opaque hashes with the same sizes/counts). The text frame is intentionally bounded and is not an author or free prose corpus.

Frozen 256 paired records: 64 familiar roots/forms, 64 completely unseen inflected anchor words whose roots were trained, 64 unseen semantic root families, 64 familiar anchors with unknown distractor words. The supplied anchors are not inferred. Require held-form absolute exact ≥85% and ≥10 percentage points beyond opaque in both seeds with no more than two losses on familiar and no extra false accepts to claim reliable morphological transfer. Keep completely unseen roots separate and do not claim synonym understanding without evidence. No worksheets enter fitting or model selection.

Initial four submissions reached all 1,050 updates and saved complete atomic checkpoints, but the evaluation script lacked the imported row-emission function and aborted before scoring. The original negative runtime outcome is retained in the queue. Correction adds the missing import, then resumes from step 1,050 (no re-training), with the same contracts and sealed data. CPU reported by the resumed result measures evaluation, not retrospectively inferred training CPU.

## Results

Matched familiar controls **64/64** for every fit. Opaque → true spelling on held inflections: **22→49/64** and **24→35/64**. It improves both seeds but falls below the preregistered 85% absolute gate; new semantic roots went **32→13** and **0→8** out of 64. A distractor group regressed 54→46 in one seed, and the other had a false-accept increase. Genuine spelling overlap is a useful signal, not a general lexical rescue worth deploying on this evidence. Preserve all four resumed checkpoints and exact optimizer state.
