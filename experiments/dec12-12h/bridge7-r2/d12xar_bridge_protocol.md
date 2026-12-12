# Bridge7 v1 preregistration — formal finite interoperability only

Question: Can a learned 7×7 interface align the compiled Name7 and Stack7 endpoints
from terminal evidence only, and is its uncertainty honest when identification fails?
All data are synthetic. Symbolic control is expected to be stronger, not a fallback
for making a failed learned arm look successful. Not a language or general math claim.

Fixed: three previous archive pairs in seed order from preflight eedb26d946b0ccb9dec65c6feebc33085ef36095dd1c4ee5769a3f1794f65498.
A single task permutation per world sampled without rejection; held true maps never used
to supervise or initialize. Table-only isomorphism is unique but NOT assumed task map.
Two compiled Name7 programs produce IDs i,j. Stack7 receives maps(i),maps(j),opcode,
known r and the addition opcode. Its final ID (in B, not remapped) is the only label.
No addresses, hidden identities or target intermodule values are supervised. Executing
compiled source and destination is granted. Not a trainable interpreter or language task.

TRAIN per world: two-step A programs. Six ordered path differences with all seven
post-shifts (42 examples, 6 independent equations); same plus a redundant closing
difference (49, still 6 independent); or replace closing difference by sum (49, seven).
Ambiguous regimes MUST NOT use observed sum or cross-regime state. Fresh fit for each.
HOLD per world: all 28 ordered pairs outside the cycle and its reversal, four partners per
source ID each side, all three opcodes, all seven offsets, lengths 6 and 10, 588 each.
The longer views repeat interface cells, not independent constraints. Diagnostic equal-ID
controls, plus subtraction-only binding changes (9 initial opcodes × 2 operand roles ×
7 contexts, both views), output-changing and neutral, plus consistent renaming.
Task labels are synthetic; held metrics deterministic censuses of these cells, no p-values.

Models: permutation p(pi) ∝ exp(sum_i theta[i,pi(i)]) over 5040 worlds, vs 49
independent source-row softmax logits, vs 1029 template logits over unshifted endpoints.
First two get identical Gaussian initializations sd=.01, per-world seeds 1201,2213,3319.
Template zero starts (uniform unseen). Adam full-batch lr .06, 320 fixed steps,
float64, one thread, likelihood of each observed final output marginalized separately,
all presentations equally weighted (not shared-world hard conditioning). No restarts.
Controls: exact 5040-world support and path propagation from terminals, uniform prior on
worlds, table-only unique isomorphism, ID identity. Separate structural symmetry control
for ambiguous regimes only: average permutation probabilities over simultaneous output
translations; no hard compatibility filtering in this arm. Exact consistency guard is
a separate nonlearned policy, never credited to learned calibration. All 27 states and
147-cell ×7 forecasts per state (+6 translation controls) frozen before reading metrics.

All gates required in every world, no tuning or pooling failures away:
1. Identified: permutation unique MAP task map, 7/7 marginal modes, >=98% correct in
   EVERY opcode and primary length, >=95% complete changed and neutral pairs, exact
   rename parity and >=20 pp vs strongest template/identity/isomorphism over each length.
   A specific benefit of bijectivity additionally requires >=5 pp over independent on
   each primary length; tying is no special benefit. Point mode uses lowest unshifted B
   ID then applies context. Report every arm (including stronger symbolic solvers).
2. Uncertainty: on EACH ambiguous regime at both primary lengths, >=98% accepted
   correct subtractions (singleton credible sets), zero accepted sums/products, >=95%
   exact-set matches per operation and max total variation <=.05 vs the uniform-on-
   compatible-maps predictive law in each operation. 95% sets retain all equal-
   probability cutoff ties within 1e-12; accept only singletons. Report compatible
   mass for the permutation arm and its symmetry control; for ambiguous observations
   do not count choosing one hidden map as success. Score output *sets* and
   abstentions, never select translation from an unobserved sum or hidden test label.
   Probability targets are finite-uniform assumptions, not real-world calibration.
3. Cost descriptive only: frozen payload compile/archive checking, solver wall, fits,
   cell materialization times and array sizes. No speed, sample independence, broad
   transfer or deployment claim. Stop at this matched trial if gates fail.

