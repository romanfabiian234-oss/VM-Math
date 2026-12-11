# V676–V677: Exact proof support and premise deletion on author validation

We used the pinned author [FOLIO v0.0 monadic slice](https://github.com/Yale-LILY/FOLIO), with the previously verified validation SHA-256 `6922c988ef10987bd6545568ee8e63e897af80994591fa20539767da58f8e3d1`. The data is CC BY-SA 4.0. This study publishes only new code and aggregate results, not the original statements or counterfactual texts. This source was used in earlier formal-label diagnostics, not an untouched model test.

## V676: Persuasiveness of retrieved premises vs exact support

204 rows were scanned. 68 rows across 34 distinct story roots had supported syntax, matching proposition counts, up to nine premises, a satisfiable original context, and an exact True/False entailment matching the published label. Ambiguous, unsupported, and conflicting annotation cases were excluded, not labeled negative. The best of two greedy deletion orders retained 306 of 376 premises across rows, making at least one deletion in 41. SAT confirmed the desired sign of entailment; 72 checks were also run with independent grounded SymPy satisfiability.

Given each row's exact support size for free, equal-size lexical-overlap retrieval preserved the formal entailment on 33/68; an input-prefix baseline on 30/68. These are not language-model scores. The oracle has the author formalization and extra supervision that the baselines do not.

## V677: Complete subset-minimal alternatives

Search a context mask; if it entails the target, shrink it to one subset-minimal proof support. Every other subset-minimal support must omit at least one member of this one, so recurse on those deletions. Cache results and prune masks that fail by monotonicity. On 12 admitted rows, full subset enumeration agreed. Of all 68 admitted rows, 67 had one subset-minimal support and one had two, with exact minimum total size 306. No subset oracle limit was hit in this search.

Deleting a single premise removed the formal entailment in 305/376 variants, turning those annotations into Unknown for the formal input. This follows from original consistency and monotonicity of entailment: deleting premises cannot force the opposite sign. The intersection of all exact subset-minimal supports predicted exactly which deletion variants changed. These variants can test whether prediction changes with evidence; they are not independent stories, and changes in the supplied formalization are not necessarily judgments about edited natural prose. No model fitted, and no validation examples relabeled in the original release.
