# When nine training answers do not become nine independent examples

A two-clause instruction reader recovered all 18 withheld signed partial functions under systematic missingness. **The grouped objective failed the preregistered superiority gate.** A pointwise reader made very few errors and the deterministic grammar parser was perfect. Use the parser if this grammar is known. This is research on supervision, not a result on natural math questions.

## What was learned?

A shared 17,316-parameter bidirectional GRU reads two tokenized statements. Clause boundaries and destination-based ordering are given. It assigns operation and ordered-argument energies, constrained by the known 144-path chart. Exact aliases are merged by log-mean-exp. There is no pretrained language model. Only lexemes enter inference; the probe vectors, status or missingness bits, labels, intermediate values and layout IDs do not.

TRAIN contains 62 exact functions. An additional 18, corresponding to four unseen operation combinations, have no exact aliases in TRAIN. Two-stage integer division is partial: equal rational expressions may have different domains. Phrases use four known clause renderers; opposite-parity combinations are withheld. Parent grouping is the exact function: 16 layouts per spelling per split, including both presentation orders. This is a test of novel **combinations**, not unseen vocabulary, lengths or operator inventory. Canonicalization makes clause reversal a duplicate view. There are 384 primary strings, not 384 independent functions.

One observation vector per TRAIN function and seed is reused for every rendering and alias. One of nine [fixed probe](../ordered-probes-r2/) letters was changed before removing observations. Full = retained; MCAR = independently erase with probability .4; MNAR = same random erasures plus always censor pre-corruption arithmetic failure. The decoder knows the channel unless marked blind. The failed preflight v1 conflated a classical nearest-word guarantee with singleton likelihood support: with two erasures and zero **visible** errors a rival can still have one visible error. The v2 diagnostic distinguishes 2e+s<3 from the sufficient support condition e+1+s<3. Model, data and protocol were unchanged; no fit preceded that fix.

## Outcomes

Exact-class macro accuracy on withheld functions × crossed clause layouts, percent. The [frozen protocol](d12xar_instruction_protocol.md) records the independent threshold choices and channel equations. [Aggregate](summary.json) includes the complementary panels, whole-class success, NLL and Brier scores.

| Supervision / architecture | 1279 | 3181 | 5279 |
|---|---:|---:|---:|
| Clean, or full grouped | 100 | 100 | 100 |
| Full pointwise | 100 | 100 | 100 |
| MCAR grouped | 100 | 97.57 | 100 |
| MCAR pointwise | 94.44 | 100 | 100 |
| **MNAR grouped** | **100** | **100** | **100** |
| MNAR pointwise | 99.31 | 100 | 100 |
| MNAR blind | 97.22 | 100 | 94.79 |
| MNAR fixed posterior CE | 82.29 | 91.67 | 80.90 |
| Mask only | 69.44 | 59.72 | 51.39 |
| Shuffled observations | 0 | 1.39 | 0 |
| Sorted clause tokens | 37.50 | 45.83 | 50 |
| Exact parser | 100 | 100 | 100 |

The required +5 percentage points over pointwise failed in every seed. On seen functions with crossed layouts the grouped model trailed the pointwise model by more than the allowed 2 points twice. Knowledge of missingness did not clear its own +3-point test against blind in all seeds. The contrast with fixed posterior CE did clear +3 points, but that does not rescue the primary comparison. No tuning or adoption.

Only 20/21/19 of 62 TRAIN observations uniquely identified a class under the assumed MNAR channel. A fixed posterior target uses the prior over TRAIN classes and no text, whereas the grouped marginal lets the reader resolve ambiguity across instruction regularities. The channel alone cannot establish intent. Masks are informative even without visible letters. Sorting each clause confounds the 12 noncommutative held classes in pairs, bounding sorted-input accuracy at 2/3 even granting the six remaining classes.

## Reproduce

Use Python 3.12, NumPy 2.5.5 and CPU PyTorch 2.8.0 as recorded, with assertions on. Run in this directory alongside the original ordered-probes package. All data generated locally. Use a new scratch directory each time because archives are immutable. These commands perform fresh fits, not verification of undistributed fitted tensors.

```sh
export PYTHONPATH="../ordered-probes-r2:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
R=$(mktemp -d)
python3 -B d12xar_instruction_data.py --threads 1 --out "$R/d12xar-instruction-data.json"
python3 -B d12xar_instruction_check_v2.py --threads 2 --out "$R/d12xar-instruction-check-v2.json"
python3 -B d12xar_instruction_fit.py --threads 2 --out "$R/d12xar-instruction-fit.json"
python3 -B d12xar_instruction_forecast.py --threads 2 --out "$R/d12xar-instruction-forecast.json"
python3 -B d12xar_instruction_score.py --threads 1 --out "$R/d12xar-instruction-score.json"
```

The first two reports are pinned, including source bytes. The remaining runtime-specific files have run-specific clocks and may be sensitive to library/hardware differences. Recorded totals: 36 paired fits × 192 balanced updates; 48.35 s measured fits and 2.91 s warm forward loops, excluding staging and serialization. This is not a throughput comparison. Raw arrays, model state and machine-specific paths are not shipped.

Independent verification reproduced 186 evidence vectors, 57,660 joint and 518,940 marginal likelihood cells. The 36 archived states (396 tensors) reproduced 36 training fixtures and every one of 7,741,440 precommitted held/diagnostic logits bit-for-bit before independent scoring. All three complete-channel grouped states matched their clean CE counterparts exactly. Aggregate verification digests are in the summary. The best possible constant or layout-only baseline is 1/18 under primary macro weighting.

