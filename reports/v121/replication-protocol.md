# V122: independent frozen replay
V121 met the declared development gate. Repeat its exact top-four end point
on published TAT-QA TEST gold (pinned SHA), excluding TRAIN or DEV table IDs,
normalized table content and identical questions; no tuning or additional
training. Replicate only if at least 25 eligible test questions and both seeds
gain at least three over the corresponding untyped arm and meet lexical overlap.
Failure retains a dev-only observation. More data and full programs/answers
must be evaluated before code/architecture promotion.
