# Independent holdout: units, relations and state

**Prospective protocol only.** No held examples have been authored or scored under this protocol. Isolate whether dimension supervision improves the choice of a complete source-grounded program, not merely unit filtering or an arithmetic match.

## Seal five matched mini-panels

Independently author six two-query or minimally edited story pairs per family (60 supported rows); add two missing, conflicting or dimension-invalid controls per family (10 unsupported rows). Include two parents per family in which a wrong source/program yields the very same numeric answer. Keep ordinary language; vary sentence order, position of the requested entity, which quantity is unknown, and where distractors appear. If a genuine English ambiguity remains after blind independent review, revise before scoring and record the change. All quantities/conversions needed for arithmetic must be explicit or in an agreed fixed unit registry.

| Family | What the pair must isolate |
|---|---|
| Reciprocal rate | Same numbers and travel goal; substitute miles per hour versus hours per mile, or hold the story fixed and ask for distance versus duration. Match the operator direction and compound unit. |
| Product vs total/remaining | Ask for shipment size, size after an adjustment, or missing amount; use compatible-unit decoys that make another legal multiplication/addition/subtraction. |
| Spent vs left | Same ordered ledger with opening balance and at least two events; switch between money spent in a specified interval and remaining balance at a specified checkpoint. A late or reversed event cannot be used for the requested state. |
| Scale | Distinguish a per-unit rate, a dimensionless replication factor and a stated conversion; invert the requested direction without predictable keyword or quantity order. |
| Compatible decoys | Competing quantities share unit and plausible magnitude but belong to a different actor, state or period. Use same-value mentions so span selection cannot be inferred by matching the answer. |

Group source siblings together; no shared concrete story, paraphrase family, or number-masked template across development and held. Freeze versioned input, independent key and blind-review adjudication hashes before any arm runs. Key each operand by exact half-open physical span and role, with a typed operation DAG, dependency/state order, output unit and strict rational result. Provide text and fixed candidate metadata only to the arms; scoring reads the separate key afterwards.

## Fair comparison and gate

1. Measure identical query-blind candidate coverage before ranking, using exact spans and approved typed programs. An uncovered row remains an end-to-end failure; show coverage and conditional results separately. Stop for extraction repair rather than interpreting model differences if coverage is under 58/60 or any family under 11/12.
2. Rank the **same candidate IDs** in all arms: strongest development-selected lexical/typed baseline (dimensions, question role, local evidence and event order); matched learned ranker without dimension-supervision loss; matched learned ranker with that loss. Keep inference-time dimensions, data, architecture, training budget, executor, seeds (37/83) and tie/refusal rules fixed across learned arms. Freeze any ranking or abstention threshold on development only. Include no gold pruning, ordering or inference-time arithmetic feedback for one arm only.
3. Primary hit requires the **whole program and exact answer with unit**: operation, original source spans/roles, dependency and state order, conversions, and exact execution under one frozen bounded executor. Allow only predeclared equivalences (commutative operand order with attached provenance; unit normalization by fixed registry). Report numeric-answer-only as diagnostic, never as a primary hit. Pair hit requires both siblings hit; report by family, same-answer decoys, supported abstentions, false accepts on controls, and coverage vs ranking vs execution failures.
4. Consider dimension supervision promising only if, against **both controls**, it gains at least four complete pairs per seed (of 30), with no family losing two or more complete pairs, no unsupported-control acceptance, and at least one gain among equal-dimension or same-result decoys. Report matched wins/losses and a parent-resampled uncertainty estimate; treat this small panel as a screen, not evidence of general math capability. No post-score held repairs or threshold tuning; any second round requires a fresh independently sealed panel.
