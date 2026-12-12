# Proposed VM-Math experiment: quantifier binding over legal assignments

Status: research protocol only; neither data admission nor training has been performed. A native Dots subagent accepted the explicit GPT-6.3 Astra selection and completed a source-grounded research assignment. The launch receipt does not separately attest the effective backend model. No Work, Codex, paid API or additional queue was used.

## Evidence and gap

[V691](scope-preference-vs-quantified-guarantee.md) improved a reading-preference score from 685 to 736 of 837 with given operator types, not language-to-plan correctness. [V693](coupled-quotas-and-shared-witness-counts.md) checked 106,076 typed cases against direct enumeration, not raw language. An exact solver cannot repair the wrong scope chosen from text.

## Falsifiable architecture test

Compare two parameter-matched scratch models (up to 0.5 million parameters): a shared small encoder, direct pointers binding entity and constraint spans, and a decoder predicting the ordered quantifier tree, role bindings and degree constraints. Both arms use the same initialization, batches, step count and inputs; add a contrastive loss to one arm only for scope/role flips. Include an inexpensive lexical or template baseline and a true-plan oracle to separate language and execution failures. Neither operator labels nor gold plans, execution outcomes, or answers enter the model. Treat genuine ambiguities as ambiguous (or abstain), not as a preferred reading presented as fact.

Pre-register groups by semantic pair, board up to role-preserving renaming, story root and wording template; no group may cross train/development/test. Audit near-duplicate templates and overlap with prior published VM-Math data. Require a frozen independent panel of at least 100 manually checked and independently authored contrast pairs before fitting or any transfer claim. Include meaning-preserving reorderings, different plans that yield the same answer, and answers that flip with scope. Score exact ordered plan **and** verified answer for both members of each pair, with abstention scored separately. Continue only at +5 percentage points against the matched arm on both seeds, with a positive paired group-bootstrap lower bound on the independent panel. Until the panel qualifies, do not admit the fit. A pilot budget from [V416 calibration](../v416/protocol.md) is 36 paired real updates to measure CPU/RSS, then up to 1,500 paired updates per seed, one process and up to two CPU threads; 8–12 minutes is only illustrative pending that measurement.

## Exact scope check

Three packages are each assigned to exactly three of four inspectors. Each of the four choices of omission is allowed for each package. The resulting 64 assignments were explicitly re-enumerated:

- Every assignment has at least one inspector common to all three packages: **true**. There are only three omissions total.
- One inspector can be named in advance and will be common to all packages in every assignment: **false**. For each named inspector there is an assignment omitting that inspector on all packages.

These differ by the order of the quantifiers over assignments and inspectors, with identical entities and counts. Existing common-witness feasibility functions should not be used as if they also determine a precommitted witness without a separate check.
