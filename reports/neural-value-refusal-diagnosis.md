# Localize frozen word-probe failures: validity or source span?

Read diagnostic only on the previously scored independent 12 cases, same checkpoint hashes, no retraining or calibration. Report whether the actual global gate rejects eligible positives. Then measure row predictions in a forced-positive diagnostic with the exact same lexical spans, both literal anchors and explicit regular aliases. This counterfactual is not used for deployment or user answers. If exact rows do not become reliable, changing a threshold cannot fix grounding.

## Result

The actual gate refused all eight eligible positives for both tag models and for the seed-37 pointer; seed-83 pointer validity accepted one but its row decoder still declined. Opening the validity gate for the diagnostic did not fix roles: tag heads emitted no usable positive row, and pointer exact rows were **4/8 and 1/8** with literal anchors. Explicit normal singular/plural aliases changed that to **5/8 and 3/8**, while incorrect rows and an accepted incomplete/infeasible case remained. The bottleneck includes grounded quantity roles, not just the validity threshold. No deployed gate was loosened, and this is not a fresh benchmark.
