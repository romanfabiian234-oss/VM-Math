# Can an operation cue improve a complete mathematical plan?

**No candidate passed all its conditions.** The best preregistered nested
candidate reached 198 exact signed functions on 409 exposed TRAIN examples
vs 185 for the reference. It did not establish robust transfer: a simpler
calibrated endpoint gave 196, and the candidate's conditional stability
was 159/390 vs 162 for a fixed lexical control. No official TEST, previously
held prompts, production changes or model selection from sibling scores.

## Scope and metrics

Pinned upstream GSM8K TRAIN, SHA-256
`17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465`.
409 two-operation tasks with three distinct physical references; the text
can contain up to six slots. The existing grouped folds contain 134/140/135
targets. The arithmetic is signed and each division must be exact.
"Exact" means the same signed partial integer map, including the domains
of intermediate operations. "Numeric" checks just the displayed numbers.
"Stable" is conditional full-function stability on the 390 eligible triples
(see COLEGAL-STABILITY.md). These TRAIN data are reused, not independent
validation. Arithmetic labels need not certify a natural interpretation.

| On the same folds | Exact /409 | Numeric /409 | Stable /390 |
|---|---:|---:|---:|
| Frozen chart | 185 | 189 | 156 |
| Contextual neural fusion | 182 | 185 | 152 |
| Repeated first-action control | 189 | 193 | 162 |
| Endpoint kernel, no new labels | 192 | 196 | 162 |
| Repeated endpoint control | 195 | 199 | 161 |
| Endpoint kernel + extra labels | 194 | 199 | 162 |
| Centered shape residual | 185 | 188 | 153 |
| Nested endpoint calibration | 196 | 201 | 160 |
| Nested pair, stratified null | 189 | 194 | 149 |
| Nested ordered pair, candidate | 198 | 203 | 159 |

### 1. Neural contextualization

The frozen chart combines geometry, pair scores and three graph models.
A new scratch convolutional reader with masked words, character trigrams,
slot attention and typed cues learned from physical TRAIN tasks plus
first actions. 558 extra rows passed strict number and neighbor screening.
Each arm uses 192 matched updates, three seeds and three folds. Repeats
match the operator, and the arity where available. Shuffled extras preserve
arity-specific action histograms. Misbinding disturbs contextual pointers
only, not the existing geometry. All arms share the extra vocabulary.

Standalone reader: 146 exact vs 109 misbound, 133 shuffled, 141 repeated.
The frozen fusion rescued 16 baseline misses but lost 19 former hits.
14 rescues and 17 losses involved composition changes. The full test
failed. The primary reader gained no license to inspect new data.

A first implementation incorrectly stacked different chart arities. The
reported version stacks seed scores per item. An archive-checking script
also shadowed a report path with a tuple during serialization; its corrected
version scored the original saved models without training them again.

### 2. Endpoint transfer

1,508 extra TRAIN prompts passed a strict text screen, the original dev
reserve exclusion, near-duplicate purge and verification of the terminal
marked arithmetic. 952 also had connected, numerically resolvable graphs;
499 had source collisions and 57 were disconnected. The latter are weak
terminal-only evidence, never full-program labels. The rare-word purge
consults all prior TRAIN texts but not held correctness. Vocabulary is
fold-local plus the same unlabeled extra pool for all kernel arms.

The lexical kernel increased correct terminal operations 226→240 among
376 unambiguous functions. For the other 33, both + and − occur in
equivalent programs; measured endpoint accuracy excludes these, though
the training pool uses the source's single spelling. Grouped repeated
points use ridge λ/multiplicity, verified against expanded duplicate fits.
Fused exact targets improved only 192→194, versus a repeated control of
195. Extra-label transfer therefore failed. The connected-only branch is
smaller and exploratory, not a selection candidate.

For a fixed ranking, only the best legal path within each operator group
can become top under a uniform additive correction to that group. Taking
the correct group separately for every example gives an **oracle** of
258/409 for a coarse terminal operation and 370/409 for an ordered pair,
not measured accuracy. Of 269 compatible endpoint predictions including
ambiguous cases, 91 cannot repair the old path using any such terminal
offset. A shape kernel centered inside compatible-terminal strata failed:
185 exact vs direct 192, shuffled 166, prior 182.

### 3. Nested ordered-pair calibration

For outer fold k, inner forecasts of either remaining fold come only from
the opposite fold. The calibrator sees neither outer labels nor outer
scores. The outer chart and text learners fit on both remaining folds.
The four linear corrections are standardized and training-scale versions
of terminal and ordered-pair evidence. Signed-equivalent recipes are
pooled as one target set. The matched null shuffles whole recipe targets
within compatible terminal sets.

The convex objective is cross-entropy to the old chart distribution
conditioned on exact gold aliases, over legal paths, plus 0.01 times
half the squared tilt norm. Its gradient at zero coincides with exact
alias marginalization; the teacher remains fixed as the tilt changes.
Newton gradients and Hessians are checked by differences. Component
scores rose 183/184/185→198/196/198; folds 54/65/66→55/72/71. But the
candidate missed 200 exact, 167 stable, and +5 against every primary
control. Uniform-alias and unmasked diagnostic siblings each scored 199;
neither replaces it. See natural-report.json for all gates and controls.

## Refit in a fresh directory

Keep the existing finite-rank-code-r2 layout with its chart, reader,
math and co-legal modules. Python 3.12.16, CPU torch 2.8.0+cpu,
NumPy 2.5.5, one worker thread. Set TRAIN to the upstream file.
Use an empty private directory; keep per-item data and states local.
Each stage runs once in a separate interpreter. No background queue or
external service is required by this public replay procedure.

```sh
set -eu
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=$(mktemp -d)
for stage in context-cv2 context-archive-v2 terminal-source terminal-kernel terminal-shape terminal-reach nested-features nested-tilt; do
  python -B d12xar_refit.py --directory "$d" --train "$TRAIN" --stage "$stage"
done
```

The original sources retain frozen predecessor digest checks. Timestamped
receipts cannot be replicated by refitting. The adapter explicitly records
new receipt hashes, rechecks them before each step, and provides new-run
chart and kernel loaders. Model state checks remain in force. The code
requires assertion checks enabled. It aborts on baseline or source drift.

**What was verified:** all 42 original archives / 1,218 arrays passed
checksums. All 36 neural reader states loaded strictly and matched fixture
outputs bit for bit (4,908 held-fold row evaluations, not distinct examples).
The adapter refused a damaged receipt and reproduced the final calibration,
split assignments, coefficients, decisions, archive pins and gate results
using the original tensors with new receipt identities. This is not a second
complete fresh training run or a promise of bitwise parity across hardware.
The boolean equality checks in the adapter evidence mean that each field
agreed, not that a candidate passed. No corpus, weights, live runtime logs,
per-item decisions or secret material are distributed.
