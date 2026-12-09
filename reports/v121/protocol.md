# V121: lexical table-row and column roles
TAT-QA hybrid multistep failed V120; this is a separate table-only hypothesis,
not a relaxed hybrid gate. Fix physical source positions and hold out by table
ID/content and normalized question against TRAIN, use all parsed number cells
(5–128; 2–4 ground-truth operands); never expose answer or derivation features.
Rank four cells using lexical overlap baseline and two equal-parameter learned
arms, with/without separately represented row and column word overlap. Retain
base union overlap, location and length ablation in both. Train two seeds
for 260 updates if minimum 150 train / 25 dev. Pilot transfer requires at least
+3 exact full-operand-coverage questions versus same-seed untyped control on
both seeds and at least as many as lexical overlap. Audit arithmetic correctness
of author trace and unique physical provenance, not full natural-language
semantics or independently hand-reviewed correctness. No answer-quality claim.
