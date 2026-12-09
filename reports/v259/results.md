# V258–V259: identifying the requested value, not just solving the system

## V258: exact projection diagnostic

Among 99 previously identified one-answer to two-answer release differences, 55 have two distinct exact rational solutions in both equation sources. For all 55, the affine equation rows also match under exactly one variable permutation after normalizing row scale; the original single answer selects exactly one named variable. This is corroborating annotation metadata, not an independent held benchmark or a solver result. The smaller output is asked for in 28/55 cases and choosing the first equation variable is right in 28/55. A lexical match using the question sentence and the **gold equation variable names** is correct on all 34 cases where it commits, abstains on 21, and is not a raw-question baseline because those variable names are supplied by the annotation. Fold 4 holds only 11 exact projections and was already used on a different diagnostic. Neither release was used for model fitting in these two jobs.

## V259: independent source gate

The [MultiMWP author release](https://github.com/OmegaGamage/multiMWP/blob/b59adfa25b5af6ba6e67b70835c120fe5d192cd8/README.md) has 4,210 English algebra lines (2,450 distinct after normalization). Of the distinct strings, 1,352 exactly match at least one examined Alg514, DRAW or Dolphin-T2 string; allowing all numeric tokens to be masked increases that count to 1,376. The normalized overlap is a lower bound, not evidence the remaining lines are new. The examined release file supplies text only, not the requested quantity, physical evidence or independently sourced answers. The authors document related upstream sources in their [paper](https://doi.org/10.1109/TASLPRO.2025.3552936). No training, model metrics, checkpoint changes, or source-text publication.

## Next admission gate

Prefer an independently authored source that explicitly identifies one requested entity and supplies more than one verifiable intermediate amount, with at least 40 training and 25 independent held groups before training. Require known dataset provenance and no same-root reuse. Score exact target entity, full operand/operation plan, and final numeric answer separately. Balance both answer rank and equation order; a second, higher-cost option is independently sourced public author questions with adjudicated symbolic labels, rather than automatically treating unmatched MultiMWP text or new edits of Alg514 as a blind set. No candidate model qualifies from either job.
