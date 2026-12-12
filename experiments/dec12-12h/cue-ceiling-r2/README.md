# Observable operator cues: finite-cohort diagnostic

This is not model accuracy, natural-language semantic validation, an independent benchmark, or a deployment policy. No model was fitted.

## Envelope and source

The already exposed official GSM8K TRAIN member at commit `3101c7d5072418e28b9008a6636bde82a006892c` has SHA-256 `17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465`. The existing qualification pipeline yields 409 physical stories. Targets are coarse final-operation sets from every signed-exact catalogue alias: 376 singleton targets and 33 addition/subtraction alternatives. These are trace/class-derived targets, not proved language meanings. The frozen cue implementation is pinned at SHA-256 `8716d08b8e609e0de137e9ba5ed2f244f67378710c7e4174cefb97d0b8d3f908`.

Each observable bucket must choose ONE shared operation. Best accuracy maximizes how many candidate sets contain that decision; it is not intersection-only. Zero-conflict coverage may accept a whole bucket only if every candidate set has a common action. Pairwise compatibility alone does not imply a global common action.

## Aggregate bounds

| Frozen observable signature | Best correct / 409 | Zero-conflict rows / 409 |
|---|---:|---:|
| 14 whole-story flags | 311 | 200 |
| 14 goal flags | 262 | 105 |
| 28 concatenated cue flags | 350 | 269 |
| 33 document flags | 365 | 314 |
| Exact goal term set | 409 | 409 |
| Exact masked goal tokens | 409 | 409 |
| Full masked tokens | 409 | 409 |

These are optimistic empirical oracle bounds on this finite cohort. A trained model can perform worse; unseen-population accuracy is not bounded by these numbers. The full scorer has additional slot/pair/context channels, so its errors cannot be attributed to a document-only ceiling.

All exact goal-term, goal-token and full-token signatures happen to be unique in this cohort. Their 100% ceiling is therefore vacuous identity capacity, not evidence that the representation has learned meaning. The preregistered condition for a conflicting exact-goal/term pair did not occur, so no raw pilot, extra annotation, fitting or eligibility relaxation followed.

## Generic reproduction

`python -B -m unittest discover -s . -p 'test_*.py'`

The bundled stdlib helper takes caller-supplied signatures and verified candidate-label sets. It returns aggregates only. Tests compare the result to exhaustive shared-decision policies on 120 synthetic datasets, including a three-way pairwise-compatible/no-common-label counterexample. No corpus rows, raw text, per-row labels or model forecasts are included. The original aggregate receipt is `513216de3d6837e2591e715d0bd48601a891dd68a83b9ed9371cd512f1e073e3`.
