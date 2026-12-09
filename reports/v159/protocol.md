# V159–V161: scope and provenance with the same words in different order

Train equal GRUs from scratch. The ordered arm receives source order, while
the bag control receives canonically sorted token IDs, making status reversal
examples identical to the control. Same data, parameters, seeds and update
budget. No arithmetic learning: clause spans, candidate numbers and threshold
are supplied. A frozen exact comparison composes the active pointer with
the threshold only when a single current clause is predicted.

Hold out wording families and preserve identical candidate counts and mention
order across each four-way group. Include explicit scope reorder, corrections,
quotation, an unseen scope cue and unseen status words. The latter is a
negative identifiability control with a fit-only vocabulary. Do not treat it
as evidence about externally pretrained language models. Primary gate: at
least 12 additional fully correct four-way groups in both seeds; report
exact roles, active pointer, final branch and wrong abstention/decision.
Analyze errors on either outcome before selecting another fit.

Preflight sealed held panel SHA-256: `3ef74d02d6c566613114633269a1c919732b32ea9a42e904eb35fc448219a373`.
