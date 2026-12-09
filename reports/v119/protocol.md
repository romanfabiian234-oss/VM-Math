# V119: natural math evidence coverage
Given five to eight physically visible numerals, retain at most four so that all
operands of the verified author trace remain available. Only rows with two to
four required numerals, valid complete two- to four-step arithmetic and unique
provenance are eligible. No results for most GSM8K questions are implied.
Compare local language cues against the same 273-parameter architecture with the
cue features zeroed (positional/question-word features remain), seeds 37/83,
240 updates, fixed top-four. Compare simple question-word overlap too. Minimum
60 eligible TRAIN and 20 eligible TEST before fitting; otherwise report data
scope. Primary criterion: +3 fully covered questions on each seed on pinned
official test after exact digit-masked dedup from train. Official test was
used in prior project experiments; this is out-of-training for this run, not
a novel blind benchmark. Full arithmetic answers/operation selection are
not scored here; require a separately verified panel and matched full solver
before claiming useful end-to-end transfer. No pretrained embeddings or weights.
