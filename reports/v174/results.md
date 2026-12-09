# V174–V176 · GSM-Plus: the frozen planner did not solve altered questions

The [authors' GSM-Plus release](https://github.com/qtli/GSM-Plus/tree/3474129ec12fcd3e8ac08cb037aca1928efca98c1/dataset) is pinned by commit and file hashes. After excluding all 300 mini seeds, the full release had 8,152 rows across all perturbations. Strict case admission preserves an authoritative final integer, unique physical source references, replayed two- to four-step author equations, and verified unchanged value-level plan. Counts below are pairs, not necessarily distinct across family. No data was used for training; prior reports evaluated some of the unperturbed GSM8K TEST questions.

| Stage | Adds an unused number | Rephrases the question |
| --- | ---: | ---: |
| V174 mini, eligible at value cap 127 | 8 | 15 |
| V175 full, remove mini seeds, same gate | 51 | 64 |
| V176 additionally restrict to V79 operations, no division | 37 | 48 |

V174 failed the planned minimum of 24 per family. V175 and V176 passed without relaxing any gate. At V176, **no frozen run answered any altered question correctly**, and no run had an exact program on an altered question. This is four frozen models on the same 85 pairs, not 340 independent pairs.

| V79 frozen arm | Correct originals (distractor, paraphrase) | Correct altered | Correct both | Oracle right on all originals and altered |
| --- | ---: | ---: | ---: | ---: |
| Conditioned, 37 | 3/37, 3/48 | 0/85 | 0/85 | 170/170 |
| Conditioned, 83 | 1/37, 2/48 | 0/85 | 0/85 | 170/170 |
| Neutral, 37 | 2/37, 2/48 | 0/85 | 0/85 | 170/170 |
| Neutral, 83 | 1/37, 3/48 | 0/85 | 0/85 | 170/170 |

DigitNet was only given the reference program in the explicitly separate oracle. In normal inference, all four ran the same frozen learned executor with no exact arithmetic fallback. Rates on original questions are already too low to isolate comparative robustness confidently. Focus on natural-text operand and intermediate grounding before investing in larger execution weights. The raw questions, solutions, and held model predictions are not included. No Work/Codex or paid resources were used.

Separate mention of authors' critical-thinking rows: the source designates 300 mini cases as having no answer, and none contain marked calculations. This census did not validate missing-evidence semantics or run V79 on those rows.
