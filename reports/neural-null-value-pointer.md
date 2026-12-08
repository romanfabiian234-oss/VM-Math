# Learn to point to “not stated” rather than a look-alike fact

Earlier global-gate pointers over-accepted incomplete value problems. Test a per-role learned missing slot instead of making all roles point to something. Same anchored text lexer, frozen arithmetic, init, corpus with partial labels/distractors, parameter layout, validity/class head and auxiliary missing-signal supervision. In the control the pointer loss is restricted to complete stories and ignores its missing head at inference. The new arm uses the same available partial labels in one categorical per-role selection with a learned null option, and refuses if any of four roles resolves to null. Frozen candidate evaluated again with null disabled to separate training effect from the inference gate. No human answer is visible online.

Freeze 320 fresh synthetic messages: familiar, paraphrased, repeated/distracting values, hard missing facts, explicit conflicting prices. Primary gate for the null arm in both seeds: ≥85% complete familiar and decoy results, at most two losses on known/decoys, and at least halving missing-fact false accepts to at most 5/64. Explicit conflicts are a separate harder scope, and no license or safety claim is made from the synthetic gate alone.

## Result

Both null-control and null-integrated arms in both seeds were already **64/64** known and numeric-decoy source/results, refused all 64 missing-fact and 64 explicit conflict cases, but scored **0/64** paraphrase positives. Frozen null ablation did not change any aggregate result. The matched baseline already had zero false accepts, so there is no measured per-role-null improvement on this new panel. These results do not establish safety or useful acceptance on authentic wording. Retain all four weights and optimizer companions.
