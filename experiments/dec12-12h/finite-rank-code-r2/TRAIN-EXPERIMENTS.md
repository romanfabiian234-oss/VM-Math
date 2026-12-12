# R2: signed function codes, direct actions and sensitivity to sentence order

This is a **TRAIN diagnostic**, not a benchmark or a deployed parser. A full match means the same signed partial integer function, including exactly where intermediate divisions are defined. The formal task follows explicit two-operation instructions using first, second and third inputs. Natural examples are reused upstream TRAIN examples with checked arithmetic, not independently validated semantic labels.

## Reproduction

Place the new modules next to d12xar_orbit_code.py, d12xar_orbit_distance.py, d12xar_symbol.py and d12xar_math/ from the finite-rank-code-r2 directory at commit 5f1387392a4f0eca4be9bcc41046211d80dcfd92. Tested on CPU with Python 3.12.16, PyTorch 2.8.0+cpu and NumPy 2.5.5, deterministic algorithms, single execution and interop threads. Keep assertions enabled.

    python d12xar_train_public.py --stage structure
    python d12xar_train_public.py --stage prospective
    python d12xar_train_public.py --stage order

The first verifies the form counts and temporal counterexamples. The second trains 48 matched models and verifies numeric NPZ archives before temporary cleanup. The third measures the paired order controls. d12xar_blind.py describes the exact preregistered model identity and challenge contract; its frozen() adapter needs original private archives, **not** required by the public driver. Subsequent retraining is not proof of earlier weight identity.

For stages data, formal, natural, chart-check or chart, add --train train.jsonl from openai/grade-school-math commit 3101c7d5072418e28b9008a6636bde82a006892c, grade_school_math/data/train.jsonl (raw SHA256 17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465). Read scripts from this repository at bc8896a24de0e01d485902663ce12fb0e35c5061; copy these into the indicated **local** directories only, without editing them:

* d12xar_reader/: d12a_runtime.py, d12a_portable_fit.py, d12a_broad_package.py from experiments/dec12-3h/two-step-broad-v1/.
* Chart stages only, d12xar_chart/: d12a_critic_portable.py, d12a_role_geometry.py, d12a_projection_runtime.py, d12a_plain_integer.py from that same three-hour folder, plus d12xa_pairwise_public.py, d12xa_units_public.py, d12xa_propagation_public.py, d12xa_chart_public.py and d12xa_whole_maps.py from experiments/dec12-12h/pairwise-transfer-v1/.

The chart fingerprint beginning f0ea53 hashes **derived examples**, not file bytes. Both the raw and derived digests matched simultaneously. The flat architecture fits 390 three-input stories, all present in the older chart cohort, with different folds. The chart also uses 19 longer-input primary stories and 179 auxiliaries. Do not combine scores as if independent.

## Reading results

* Semantic-symbol assisted direct classification did not meet the original formal or natural gates. Decoding the symbols themselves was exploratory. A subsequent matched action factorization proved a stronger comparator on the two new formal orderings. The operator split holds out operator blocks, not necessarily unseen equivalence classes. The evaluator assigns folds using labels only **after** all prospective predictions; this is not an online router.
* Clause swapping changes 456–457 of 576 decisions per seed in the frozen action model despite identical word multisets. Each program contributes four paired forms. Definition-first normalization merely restores the reference input for two explicit ordinal productions; it is a narrow deterministic baseline. Both learned controls trail it. Discarding order conflates all six deliberately noncommuting update controls. **Do not reorder free prose or imperative update chains.**
* Natural chart: 183 original, 185 alternate valid map, 188 signed rank, 186 frequency-matched permuted rank, 185 source actions out of 409. Gate rejected. The 18 probe marginals shape a training loss, not an independent inference channel. A higher ensemble count alone says nothing about reliability.
* The original chart metadata probe referenced a non-reexported constant. The corrected v2 adapter reads the same published constant directly. No training filter changed. Raw loss sequences and individual forecasts, names, corpus text, model state and private challenges are omitted. See d12xar-training-report.json for per-seed aggregates and digests.
