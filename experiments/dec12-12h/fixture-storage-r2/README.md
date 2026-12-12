# Lossless two-prior fixture (opt-in, experimental)

The two lexical kernel indexes used in [the natural model study](../natural-operators-r2/) contain postings, vocabulary, and weights. This is a **private storage** option for that pair, not a network interchange format or a model release. No such payload is shipped. Encoding and decoding do not train, quantize, or evaluate a language model. Existing defaults are unchanged.

## Synthetic check

With Python 3.12, standard-library lzma and NumPy (measured on 2.5.5), in this folder:

```sh
python -B -m unittest -v test_d12xar_fixture_pair.py
```

The tests build only fresh synthetic arrays. `encode((endpoint, joint))` takes two trusted Prior objects (or original Postings of the same layout). `decode(blob, expected_sha256)` returns a pair of Prior records, not predictors. Their lookup, idf, inv, root, rows, tf, ptr, w, b fields and derived n correspond directly to the original index. Keep output bytes, vocabulary and parameters private. A matching digest checks integrity **only if** the caller supplies a separately trusted digest: hashing an unknown input oneself does not authenticate it. Use trusted locally generated input only.

## Format and limits

Exactly one complete XZ stream, no trailing members, bytes or padding. The writer uses preset 6. At most 4 MiB compressed, 8 MiB uncompressed, 64 MiB XZ decoder memory limit (not a limit on total process RAM). No arbitrary array descriptors or object serialization. The fixed little-endian header identifies VMPAIR01; the loader checks field dimensions and total payload length before constructing arrays. The two output widths are fixed at 4 and 24. Each index has 2–4,096 support rows, 1–65,535 terms and at most 750,000 postings. Each term needs at least two support rows in strictly increasing order; counts are uint8 in 1–255. Float arrays are finite binary64. Input W must be C- or F-contiguous; preserve that layout in addition to the scalar bytes. Array identity, strides outside this convention, arbitrary input object identity and application state are not serialized.

An ordered term key has 3 or 4 components: strings (at most 4,096 UTF-8 bytes) or int16 tags. The combined dictionary has at most 32,768 entries and 512 KiB. The fourth uint16 ID uses 65535 for absent. Key IDs, per-term widths and per-term reset row deltas use separate low/high byte planes. Width sums and support bounds are checked before expanding postings. Tests include dictionary edge cases, C/F layouts, negative zero, max counts, refusal on array inconsistency, missing/trailing data and mismatched hashes.

## Single confirmation on private research fixtures

The attached aggregate `storage.json` is **for this exact source**, not the earlier screening prototype. Original support indexes from three archived official GSM8K TRAIN folds, two indexes per fold, were reconstructed in memory. No TEST, fit, natural predictions, corpus metrics or exported fixture. The historical timed benchmark needs the private archived support and coefficients and is **not** reproduced by the synthetic interface tests.

| Fold | NPZ deflated | Whole deflate-9 | Whole XZ-6 | This fixture | Saving vs XZ | Load XZ → fixture (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 922909 | 917029 | 614580 | 523384 | 14.84% | 54.49 → 38.35 |
| 1 | 925531 | 920223 | 614568 | 523884 | 14.76% | 55.65 → 38.31 |
| 2 | 918122 | 912722 | 610804 | 520708 | 14.75% | 57.37 → 38.71 |

Sizes in bytes. NPZ deflated uses per-member compression; the other two baselines compress an uncompressed NPZ archive as one stream with zlib level 9 or XZ preset 6. Those archives include the ordered list of term keys as compact JSON UTF-8 and the same numeric arrays. The size reference was the smallest control per fold. A search-free confirmation required ≥10% saving and median load ≤1.25× that control in each fold. Both passed. All four formats preserved ordered lookup, shapes, dtypes, bytes, W layout and four feature-query probes per index (empty, OOV, repeated/strided keys and tail keys).

Eight rotated timed reads per format per fold, each from an in-memory buffer to fresh indexes including SHA-256 and lookup reconstruction. Collection outside the timer. No OS/file access, import, model startup or inference measured. **Not** a total model speed or memory claim. NPZ reads already took 39.25–40.99 ms; whole deflate was also comparable, sometimes slightly faster than the fixture. Writes (one each including SHA) took 0.432–0.441 s here versus 0.103–0.108 s for NPZ and 0.610–0.813 s for whole XZ. Prefer NPZ for frequent rewriting when size is secondary. These timings are descriptive, not a hardware-independent guarantee.
