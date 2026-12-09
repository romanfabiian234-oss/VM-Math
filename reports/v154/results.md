# V154–V156: adding number-local wording did not improve raw condition grounding

Four scratch networks (3,902 parameters each; two seeds, 240 updates, same
1,000 training rows) were evaluated on 320 authored held rows. No tuning on
the held split, no external-corpus or full mathematical reasoning claim.

| Arm | Exact roles / 320 | Correct branches and fixed outputs / 320 | All ten roles correct / 32 groups |
| --- | ---: | ---: | ---: |
| Position/count, both seeds | 160 | 256 | 0 |
| Number-local text, seed 37 | 144 | 240 | 0 |
| Number-local text, seed 83 | 144 | 224 | 0 |

Both local models abstained correctly on missing measurements (64/64), but
only on 32/64 conflicts; the position/count control detected both categories
in this panel. This panel makes missing/conflicting cases partly inferable
from candidate count, so the control is not evidence of semantic skill.
Equality can also yield the correct output even when role prediction is
wrong; score role and answer separately. The exact-role primary gain was
−16 in both seeds against a preregistered +24 minimum. No promotion.

Queue: first ready-to-start 0.080 s, training-to-held 0.010 s, and
held-to-diagnostic 0.011 s, with no new user message between jobs.
Cloud CPU only, no more than two heavy jobs, peak observed job RSS 283 MiB.
The preceding compute-free interval was 1,786.10 s with no registered
executable successor; this is not continuous inter-session computation.

Next: build count-matched counterfactuals with the same numbers and mention
order but different provenance; distinguish conflicting current readings
from historical and corrected readings. A non-neural clause-linking rule is
a useful comparison for explicit phrasing; its failures should guide a
parameter-matched clause-level model before scaling.
Queue unit tests: 12 passed; frontier tests: see command result.
