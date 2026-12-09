# V165–V167: current-number selection from an unsegmented statement

Both matched bidirectional GRUs get raw token order and identical numeric
positions, but no clause boundaries or structural annotations at inference.
Test auxiliary mention-status supervision against answer-only supervision.
Three numeric mentions stay available in every case; use the same numbers
within each four-case group. Require exact current mention or abstention.
Compare below/above threshold with a fixed rule; threshold remains supplied.
Do not claim fully neural raw math or corpus transfer.

Matched seeds, architecture, training rows and 260 updates. Observation,
threshold, distractor, quote, correction, relative clause, double negation,
conflict and missing roles are evaluated as applicable. Predeclared gate:
+8 complete groups in each seed and no additional unwarranted decisions.
Retain separate diagnostics on either outcome.
Panel digest before training: 1419037556e9fbbe5f3dff39fe25aec326f26c823b1356dc36382ea24c75925b
