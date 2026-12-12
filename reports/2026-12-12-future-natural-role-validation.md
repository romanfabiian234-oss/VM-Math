# Natural role binding: a future test of when an answer is safer than a plan

**Proposal only. No natural examples were collected, scored, or assigned to a split for this proposal.** The central question is whether a reader can avoid choosing a role assignment the text does not establish while still answering a question whose value is forced. A separate question is whether that value survives a lawful change of quantities. No automatic integration into VM-Math is proposed.

## Why test this?

In the earlier raw TRAIN review of 28 selected subtraction questions, 16 agreed ordered pairs all had positive differences. That pilot could not discriminate signed subtraction from taking an absolute value on those pairs. Do not reuse the pilot or treat 16/28 as a prevalence estimate.

In the formal RC1 diagnostic, 156 of 5,928 singleton numeric projections had neither endpoint fixed. The 43,904 queries reused only 516 synthetic frames. This establishes a distinction worth looking for, **not** how common it is in prose. RC1 assumes known binary roles and coefficients. A natural problem is not automatically in that channel.

Think of two deliveries whose destination labels are unreadable. If their quantities are different, a question about the absolute gap between the two bins can be answerable even though an ordered difference is not. If both deliveries happen to have the same quantity, today's balance of a particular bin can be known while its source and the formula for a later delivery are not. These are design examples, not data.

## 1. Freeze sources and sampling before reading answers

* Use only newly authorized material with verified rights and a reliable record of prior exposure. Exclude old research panels and their descendants, official evaluation splits, protected reserves and all prior raw-review families. Missing exclusion records are not evidence of non-overlap. If a candidate source cannot be cleared, stop the transfer study; do not try to reconstruct lost panels.
* Freeze a source revision, exact immutable raw bytes or exact byte-generation recipe, license, parser/version, normalization, salt, selection and ordering algorithm, and SHA-256 manifests. Group before sampling by shared passage, author/episode, template lineage, named-event context and all regenerated variants. Join exact duplicates and near-duplicates using a predeclared text-only rule; review borderline joins blind to labels. Over-group rather than split a doubtful lineage. Class labels, computed answers and candidate scores may not determine grouping or selection.
* For a bounded **feasibility study**, propose a single draw of up to 240 distinct families, one original each. Propose a uniform draw over eligible families, without any desired-answer quotas. Freeze a public, independent random salt before accessing the candidate pool. Rank families by SHA-256 of the UTF-8 encoding of salt, a newline, and canonical family ID, breaking ties by the ID. Select the first original per family by a separately salted record-ID rank, before human review. Report unsupported and rejected families in the original denominator, without replacement. Store sensitive bytes and labels privately, and verify byte-for-byte replay before measurement.
* This draw would be developmental, not a transfer result. A later confirmatory test needs another independently sourced, family-disjoint collection, a locked reader, frozen outputs before independent scoring, and its own precision/power plan. Do not choose a winning reader on the feasibility draw and call the draw a test.

## 2. Record what the language licenses

Two reviewers independently receive only the raw prompt, neutral occurrence IDs with exact offsets, and a common empty schema. Neither sees the source solution, official answer, arithmetic trace, model ranking, other reviewer's record, or intended intervention. Both seal hashes before reconciliation.

Record separately:

1. Physical occurrences, event/entity/time and unit/scale; whether two mentions provably denote the same measurement. Equal values do not imply common origin.
2. Requested entity, output type and orientation. Mark absolute gap, signed difference and control cases separately. Do not infer direction from which number is larger.
3. Ordered source roles, computed registers and aliases, with an evidence span for each link. Distinguish an explicit disjunction from a reviewer's inability to parse. A choice not justified by the prompt stays unresolved.
4. Admissible input relations and intermediate conditions, such as whole items, exact division, rounding, stocks and branch equality. No tacit nonnegativity filter or fallback. Mark each condition stated, convention-dependent or unknown.
5. For a finite, auditable candidate set, the readings consistent jointly with all clauses. A candidate is not supported merely because it computes the supplied answer. Never assemble a pair from two incompatible readings.

A verifier independent of the reader checks the evidence, completeness of alternatives within the declared frame, and lawful counterexamples or proofs. Reviewer agreement alone is not truth. Preserve disagreements, absent information, unsupported arithmetic, contradicted premises and agreed ambiguity as distinct outcomes. A source answer may be compared only after the raw schemas are sealed; it cannot adjudicate an occurrence by numeric coincidence.

The natural primary allows **no discarded evidence**. A separately designed measured-response study could allow a known error budget only with independent provenance for each logical observation. One copied answer is not several measurements. If one omission is authorized, it must be the same omission for both endpoints; an incorrect semantic annotation is not automatically a one-response error.

## 3. Evaluate three different objects

For each jointly admissible reading r, retain the binding graph, a typed partial function f_r and its result on the given quantities x. Track definedness, output unit and value, not only a scalar. Group only explicitly justified aliases. Empty support means contradiction *within a complete declared frame*, not certainty. An unclosed frame means unresolved.

* **Role support:** exact set of ordered bindings, including correlations and source occurrence IDs. A unique answer is not permission to output a unique provenance graph.
* **Today's answer:** definitive only when support is nonempty, every reading is defined, and all outputs coincide in the requested type and unit. One possible undefined reading blocks a definitive answer. Report undefined-only separately from a mix of defined and undefined.
* **Transfer of that answer rule:** compare f_r as partial functions on a declared lawful family of inputs. “Invariant” means the readings agree with one another at each admissible input, including definedness, not that the output remains numerically constant as quantities change. Require an exact argument, or exhaustive coverage of an explicitly finite domain. A single admissible difference disproves equivalence. A failed search does not prove it.

Classify only complete supported frames. Keep contradictions and all-undefined frames separate. If there are multiple possible answers today or mixed definedness today, label **A**. Otherwise a single typed answer is forced today; distinguish:

* **U**: one binding and one verified plan.
* **I**: multiple bindings but provably identical typed functions.
* **P**: distinct readings with a proof of different functions despite today's agreement.

Log the remaining cases separately, including one binding with several equivalent plans, incomplete evidence, out-of-scope and unresolved equivalence. In particular, P warrants a number today but not a claim that its underlying formula is identified.

For independently authored companion prompts, freeze them before reader outputs and keep them in the parent family. Include all of: coherent renames that preserve referents; role or target swaps that change the directed result; negative, zero and positive directed differences; absolute questions matched to signed ones; valid changes breaking accidental equalities; and guard or unit boundaries when applicable. Re-review the changed prompt independently. Do not count a synthetic numeric edit as a new human label. Never vary two co-referent quantities independently, silently change an event, or classify an illegal intervention as evidence of ambiguity.

## 4. Determine whether learning merits a later test

Before any reader comparison require at least 24 distinct jointly verified families in **each** of U, I, P and A, and at least eight independently grounded directed originals of **each** sign (negative, zero and positive). These are proposed feasibility minima, not adequate evidence of a small generalization gain. Require at least eight distinct families where the justified joint target support differs from a product of independent endpoint sets, **and the difference changes numeric certainty**. For this last gate restrict the comparison to a fixed target, fixed operators and jointly identified candidate endpoints within the same units. If a Cartesian pair cannot even be evaluated as that type, record the incompatibility separately rather than manufacturing a number. If support fails, publish the exact shortfall and stop. No refill, threshold relaxation or rescuing the draw with variants.

On an admitted set, distinguish supplied-frame inference from end-to-end reading. Compare exact typed inference, independent endpoint products, abstention whenever roles are not unique, and a single most likely plan. The independent-product diagnostic holds the endpoints' marginal supports fixed. Its extra combinations can cause unjustified abstention, not false numeric certainty, provided they form a superset and all validity obligations are retained. The single-plan control tests the opposite failure: a forced-looking guess. For end-to-end controls add the strongest frozen lexical/recency, larger-minus-smaller and absolute-gap rules with identical raw inputs. Report unsupported frames and omitted worlds. A gold-frame oracle is a ceiling, never an input to a competing raw reader.

Primary outputs per family: exact joint binding set, correct definitive numeric answers, false definitive answers, false role-certainty claims, and refusals by reason. Report both coverage and error among definitive answers, with zero coverage marked undefined rather than zero risk. Report the fraction of I and P that can be answered without inventing a source; track P failures after a lawful perturbation separately. For A measure inappropriate certainty, not whether a guess happened to match an author's solution. Treat a newly asked quantity in a familiar frame separately from a new source or wording. Require all members correct for paired contrasts. Give original-only and companion results separately.

Use the family as the sampling and uncertainty unit, not a query, repeated mention, or reviewer vote. Compare matched differences and publish all signs and strata, including failures. A gain only on favorable positive differences, familiar templates, supplied frames or abstention-heavy subsets does not justify a language claim. No promotion criterion, reader fit or use of protected tests is authorized by this design.
