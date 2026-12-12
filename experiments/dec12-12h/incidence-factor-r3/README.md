# Mandatory-incidence partition factorization (experimental, opt-in)

A fixed-source optimization of a supplied additive-score probability model, not a
language model or a default serving change. No trained weights or corpus.

## Exact model and proof

Each operand chooses a time-eligible source, unrestricted reuse, and EVERY
nonfinal register must occur at least once. For every mandatory register, connect
all operand positions where it is eligible. Connected components of this incidence
graph are independent constraint factors. Physical/optional sources impose no
coupling under unrestricted reuse. Positions incident to no mandatory source are
independent local softmax factors. The graph weight product and feasibility event
therefore factor; log-partitions add and marginals concatenate. This is a statement
about supplied incidence, not inferred numerical meaning or visible-unit labels.

The same frozen candidate was checked on all 8,870 heterogeneous clean finite
contexts and by a separate reviewer with explicit weighted graph enumeration and
gradient checks. FP64 errors were below 4e-15 for logZ and 5e-16 for marginals in
these checks. This is NOT bit identity or an unconditional floating error bound.
The original score-based MAP decoder is retained unchanged in both pipelines,
including its original tie behavior. Marginal-based downstream decisions can still
be tie-sensitive. Unknown/natural inputs, read-once sources and other constraints
are not part of this contract. Cached layouts are bound to exact source support.

## Scoped measured result, all regimes retained

Three fixed n=6,m=6 profiles: all-one flat, two-value alternating chain, and
five distinct register-output chain; batch sizes 1,32,256. Five paired rounds.
After an initial screening run, the complete 2,061,117-byte input stream was
independently rebuilt by integer/struct generation and frozen before confirmation.
The candidate and controls were not changed. All nine regimes are in evidence.json.

Preset confirmation scope: maximum incidence-component state count below 32 AND
batch >=32. All four scoped cases exceeded 1.1x warm full-pipeline speed:
1.355x/1.899x (two-value batch32/256), 2.140x/1.649x (distinct batch32/256).
Singletons were slower (0.80–0.96x); flat batches were approximately 1.02–1.04x.
These are CPU crossovers, not a universal speedup. The retained original decoder
limits end-to-end gains. Independent cold Python processes include import, input
parse, bind and compute: startup dominates, reducing split batch256 end-to-end
benefit to approximately 1.07–1.09x. No RAM gain is claimed: ru_maxrss was
inconclusive and potentially inherited. No extrapolation from state counts to RAM.

## Reproduce, standard Python + NumPy

Run from this folder with a fresh destination for input material:

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python make_inputs.py --out /tmp/factor.inputs.jsonl
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest -v test_factor.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmark.py --inputs /tmp/factor.inputs.jsonl --out /tmp/factor-report.json
```

reproduction.json pins exact material bytes, source hashes, fixed order, generation
formula, environment and all-case scope. No RNG or hidden split. The benchmark
wrapper only adapts paths/CLI for portability; candidate/reference source bytes
are identical to the recorded experiment. Timings are machine-dependent, not
byte-reproducible outputs. Input material is generated locally and is not included
in this source-only bundle; keep materialized files in approved private storage.
