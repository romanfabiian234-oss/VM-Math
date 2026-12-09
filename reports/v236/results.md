# A compact scratch readout seldom changed its answer on human scope edits
The V235 preregistered cohort provides 723 training and 795 held question groups; no training on dev/test, no metadata (cue, variant ID or original root) provided to the model. Each seed sees identical question/passages, paired batch indices and 420 updates; the only change is whether passage tokens retain natural order. Same initialized readout and trainable vocabulary each pair. Official held scores in order seed 53/97:

| Measure | Natural order | Sorted control |
|---|---:|---:|
| Both original and scope answers exact /795 | 36 / 25 | 41 / 24 |
| All four exact /795 | 7 / 4 | 13 / 7 |
| Any prediction changed on required edit /795 | 65 / 47 | 61 / 49 |
| Exact pairs among questions with digits /103 | 3 / 1 | 7 / 1 |

The special-order readout failed the preregistered same-seed threshold, and both treatments usually ignored the edit. This diagnoses a mostly invariant decision on the pair, not absent ability in larger models; an answer string alone or a digit in the question is not evidence of arithmetic. No integration or scaling. Code, eligibility seals, original comparison weights' SHA-256 and metric receipts saved; raw held examples and weights are not redistributed in this commit. The four weights remain in the cloud study ledger for verification at the time of this report.
 
Next meaningful hypothesis: train a relation loss on original→scope and original→paraphrase contrasts while requiring singleton predictions at inference. Evaluation should be on a genuinely separate source, split/labels sealed before fit, with identical independent order-aware parameters and independent arithmetic judge. Do not tune to these published held scores.
