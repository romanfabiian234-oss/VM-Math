# V364: learned event scope before signed arithmetic

The 10 December Seattle restart followed the previous closeout. This pilot tests selection of the completed transfer event and its quantity when a proposed action points the other way. Two short fits per seed use CPU only. Frozen data: 480 training examples per seed, 192 held rows across 48 paired groups from six internally authored wording families (not 192 independent problems). Numbers 2–29 in fit and 30–79 in evaluation. Held panel hash: `019203885c5b40fa07b6a8bd47fa22bc7901695bf0208b9f9a7318af04771d26`.

| Arm | Exact sign and operand /192 | Both signs and both wordings /48 | Both signs /96 | Both wordings /96 |
|---|---:|---:|---:|---:|
| Fixed second verb and last number | 112 | 24 | 56 | 48 |
| Bag baseline 37 | 72 | 0 | 0 | 21 |
| GRU 37 | 114 | 16 | 40 | 48 |
| Bag baseline 83 | 48 | 0 | 0 | 16 |
| GRU 83 | 133 | 13 | 61 | 37 |

The end answer equals the plan score here because only one signed quantity changes and the quantities are distinct. The sequence model learned the training set (480/480 both seeds); it did **not** beat the fixed heuristic on the whole held groups. The preregistered threshold was at least eight extra complete groups over both baselines and at least 24/48 per seed. **Not passed.** No recommended promotion, no scaling, no claim of independent human-written transfer. Bag and GRU used matched draws/settings, not matched active parameter counts (4,420 vs 12,772), so the architecture effect is not isolated.

Actual sequential jobs began at 23:58:41.283852917 UTC and ended at 23:58:50.448034197 UTC. After seed 37 saved its checkpoint, seed 83 started 0.0025 s after the first job end marker, in the same run, with no scheduled wake between them. This is specific handoff evidence, not a claim of continuous execution between sessions. No production weights/defaults or main changed.
