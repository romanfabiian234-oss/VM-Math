# V165–V167 · transfer of current-number grounding to unsegmented text

Four scratch BiGRU fits; 5,370 parameters, 432 training rows, 260 updates per
fit, two seeds per arm. No gold clause boundaries at inference. Numeric
positions and threshold were supplied. Held panel: 240 authored cases, 60
groups; no external corpus or purely neural arithmetic claim.

| Arm | Exact pointer and final branch / 240 | Whole groups / 60 | Wrong abstentions | Wrong decisions |
| --- | ---: | ---: | ---: | ---: |
| Answer-only, seed 37 | 204 | 24 | 12 | 0 |
| Answer-only, seed 83 | 168 | 12 | 24 | 48 |
| Auxiliary provenance labels, seed 37 | 132 | 0 | 108 | 0 |
| Auxiliary provenance labels, seed 83 | 144 | 0 | 48 | 48 |

The segmented-span lead from V162 did not transfer as improved final
answers to this matched raw-input design. Extra labels increased refusal
of answerable cases and reduced perfect groups in both seeds. No default
changed. At most two heavy jobs; observed peak 281 MiB per job.
Ready→start 0.095s; training→held 0.011s; held→diagnostic 0.020s.
The previous 401.93s were compute-free, including the interval between turns.

Follow-up: [rejection versus ranking](../v168/results.md).
