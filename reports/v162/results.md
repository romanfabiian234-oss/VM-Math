# V162–V164: span supervision stabilized evidence selection on a composed test

Four scratch fits, 3,987 parameters each, 250 updates. Both arms use the
same architecture and learned pooling; only the span-supervised arm gets
a loss for choosing the live status token. No gold evidence is supplied
to the model at inference. Numbers, clause boundaries and the fixed branch
threshold are supplied, so this is not a raw end-to-end math evaluation.

| Arm | Both status spans / 288 | Exact status pair / 288 | Final branch / 288 | Whole groups / 72 |
| --- | ---: | ---: | ---: | ---: |
| No span supervision, seed 37 | 0 | 240 | 256 | 56 |
| No span supervision, seed 83 | 6 | 288 | 288 | 72 |
| Span supervision, each seed | 288 | 288 | 288 | 72 |

Evidence selection improved in both matched seeds. Final branch improved
in one and tied the already-perfect control in the other. Wrong abstentions
fell from 32/0 to 0/0; false decisions were zero throughout. The predeclared
gate required +8 groups in both seeds: observed +16 and 0, so it did not
pass and defaults are unchanged. Controls do not prove that attention
weights are faithful explanations outside the supervised task. Held text
uses known status words with authored compositional changes; it is not
an independent natural corpus or a test of unknown labels.

Autonomous handoff: ready→start 0.091 s; fit→held 0.015 s; held→diagnosis
0.012 s. The 89.49 s between distinct series was drafting, preflight and
saving the previous result, not a live training interval. Peak 282 MiB per
job, no more than two heavy jobs; only Dot Cloud CPU.

Next: independently author unsegmented scope cases with multiple facts in a
single sentence, double negatives, and a quoted correction of another
number. Match controls; evaluate exact span, numeric pointer and full
answer, retaining legitimate ambiguity and measuring false decisions.
