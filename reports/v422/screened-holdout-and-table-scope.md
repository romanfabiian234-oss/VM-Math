# V482–V488: Better holdout hygiene, then exact table interpretations

## Bound direction did not improve after decontamination

Of 410 other linear OptiBench records, 306 were flagged against the pinned NL4Opt splits under masked 4-token Jaccard/containment screening. We fixed a 29-candidate stratified panel without opening numeric result maps or model predictions. Within-release graph clustering found 69 nonsingleton clusters (605 items → 512 obvious text-root clusters), dropping seven candidates. Manual source-prompt review detected three further table/prose copies with little surface overlap and two ineligible numeric-anchor cases. No replacements were sampled. This leaves 17 manually checked roots and 42 eligible anchors, still not proof of a pristine natural benchmark.

| Same 42 grounded numbers | Full | Original sentence | ±7 tokens |
|---|---:|---:|---:|
| Nearest cue from historical training only | 35 | 35 | 35 |
| Frozen direct model, seed 47 | 35 | 34 | 35 |
| Frozen direct model, seed 83 | 33 | 33 | 33 |
| Frozen span model, seed 47 | 34 | 34 | 34 |
| Frozen span model, seed 83 | 34 | 34 | 34 |

All four neural arms correctly classified all anchors in two of four mixed-direction roots; nearest cue handled three. Reducing mean input from 231.6 to 14.9 tokens changed no neural decisions on this panel; shortening to sentences changed one correct neural decision to wrong. Nearest cue changed six predictions either way with no net gain. This is a diagnostic of limited use of distant context, not a choice to discard context for deployment. No additional fitting.

## Why a correctly anchored number is not sufficient

- **V486, repeated station-table label:** with the explicit symmetric completion the optimum is two. If a directed row is genuinely missing and independent edges can vary, one is possible, but two are necessary for a guaranteed plan; (2,4) is a common witness. 4,320 generated completions independently checked. Report assumptions rather than silently repair the label.
- **V487, machine × product transport:** exact minimum **2,910** under intended axes, versus **2,815** for authored transposition. Both produce feasible shipments but the transposed optimum does not pass the intended residual proof. Verified 1,061 feasible and 39 infeasible generated controls; 1,061 corrupted witness totals rejected.
- **V488, activation and shared effort:** fixed setup charges give optimum **75** vs **250** under an alternative that omits charges (12,908 independently enumerated assignments). Treating workers as assigned to one output rather than as co-producers gives **11,900** vs **4,000** for the alternate reading; 620 generated reachability comparisons. The second result is conditional, not an assertion that both interpretations were in the original key.

**Decision:** do not adopt historical bound classifiers or train on benchmark results. New bidirectional supervision needs independently verified attachments, unit roles and scope; more same-template examples will not answer the question. Typed exact verifiers provide useful test evidence without claiming understanding.
