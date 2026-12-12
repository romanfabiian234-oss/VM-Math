# Compact physical-quantity scorer: same decisions, less support storage

This is an opt-in implementation of the nested candidate in
NATURAL-OPERATORS.md. Its scientific gate **still failed**. No new accuracy
claim, new lexical shortcuts, deployment or TEST access. The source scores
**198/409** for signed exact formula on reused, masked TRAIN; strict raw
ingress accepts 405 and refuses four. Agreement below means agreement with
the existing scorer, not with a human reading.

## What changed

Recompute the two fitted kernel priors using inverted lists. Preserve every
retained term and its document frequency. Store support IDs in uint16, term
counts in uint8, and floating weights, IDFs and norms in their original
precision. For each common feature, the old map scales sqrt(count) by its
tag weight and sqrt(1 + log((1+n)/(1+df))). Scatter products into support
rows, cosine normalize, then apply 0.8k + 0.2k² before ridge readout.
This is the same map in real arithmetic, **not** weight quantization.
Only nonempty shared vocabularies, 1..65535 supports, fewer than 2³¹
postings and training counts 1..255 are supported. An empty shared
vocabulary is rejected even though a dense kernel could return its center.

Share quantity features across geometry, edge and neural components.
Typed Boolean matrices use unit equality, exponents and goal membership.
Anonymous renaming leaves them unchanged even if a compound unit yields
a different cache key. Retain unknown vs dimensionless; discard only
goal dimensions never occurring among inputs. Cache up to 128 anonymous
matrices of arities 3 and 4; inherited feature caches can hold masked text.
No answer cache. The compact scorer returns a candidate plan and value;
it does not establish that either matches the intended question.

## CPU timing and storage

Median seconds for 409 raw inputs, including parsing, refusals, legal
masking and signed decoding. Four rotated orders per fold and batch
size; sum fold times for each round before taking the median. CPU one
thread. Clear text-specific and anonymous matrix caches before each pass.
Warm model/layout, arity maps and libraries. Exclude loading and
compilation. Exact same outputs across all passes.

| Reference layout | Batch 1 | Batch 32 | Two kernel priors per fold |
|---|---:|---:|---:|
| Dense, active columns only | 1.681 | 0.996 | 572–579 MB |
| FP64 postings | 1.726 | 1.049 | 5.55–5.58 MB |
| FP64 postings + shared extraction | **1.257** | **0.725** | 5.55–5.58 MB |
| Counts + shared extraction | 1.344 | 0.790 | **2.85–2.86 MB** |

Storage means numeric payloads plus UTF-8 JSON vocabulary bytes, decimal
MB rounded (not Python object overhead, allocator, frameworks or resident
memory). The remaining geometry/graph weights and tilt add 189,696 bytes.
Comparators are newly defined layouts, not older production measurements.
In the timing harness multiple layouts coexist; the table counts arrays
needed by each layout separately. Sharing, not count compression, drives
the speed gain. The smaller variant costs 7–9% vs shared floating postings.
Four passes on one CPU do not establish performance elsewhere.

## Decision evidence and fallback

For the fixed 409 masked prompts, the entire stable descending path order
matched the archived reference under all three tested layouts: fold batch,
batch 32, singleton. Under single-vector first-legal decoding, identical
order through the first total path (here: no division) suffices: a later
path cannot win. Thus the compared vectors at each fixed prompt also
select identical plans on **every** permitted 0..999999 slot replacement,
including repeats and zeros. This does not imply invariance to changing
the text, changing the model, arbitrary batching, or mixing probabilities.
Identical choices on the displayed magnitudes alone would be insufficient.
One-ULP and changing-legality controls show why.

Within each comparison the top legal gap exceeded twice the actual maximum
absolute perturbation; the smallest observed gap was 0.0016476, largest
perturbation below 7.90e-7. The singleton wrapper separately falls back
when the two leading legal scores differ by at most 1e-5. That trigger
is empirical, **not a global bound for unseen prompts**. The original
dense single-query computation reconstructed from counts agreed bit for
bit for both kernel outputs on one genuine case per fold, and on five
independent synthetic controls. Exact ties, near ties, illegal-path ties,
empty and out-of-vocabulary queries were checked. The fallback can take
seconds and over 1 GB of temporary memory; it rejects supports above
2100 rows or over 75 million dense entries including the query. It was
not needed on the 405 accepted prompts. A separate four-pass singleton
comparison gave 1.384 s plain vs 1.431 s guarded; not a measurement of
worst-case fallback latency.

## Reproduce

Keep these source files beside the prior natural-operator modules and
their pinned dependencies. Follow NATURAL-OPERATORS.md to generate
private refit receipts in `$d` using pinned official `$TRAIN` and the
documented CPU environment, then run, without Python optimization:
```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for mode in compare bench guarded; do
  python -B d12xar_postings_replay.py --train "$TRAIN" --directory "$d" --mode "$mode"
done
```
For a single local call choose **one fixed fold** in advance; the scored
fold routing is an offline study design, not an inference router:
```python
from pathlib import Path
import d12xar_postings_replay as r
import d12xar_postings_guard as guard

r.H.J.setup()
folder = Path("my-private-refit")
spec = r.begin(Path("train.jsonl"), folder)
state, _, _ = r.fitted(spec, folder, 0)
print(guard.solve("There are 3 boxes of 6 pens. Jo uses 2 pens. How many pens remain?", state))
```

The portable adapter was checked with new report identities over the
original numerical states, all 409 order comparisons, 24 layout calls
and the guarded benchmark. The main benchmark records the original
four-arm study, not a second complete refit. Do not distribute private
support, prompts, vocabulary, numeric state or per-item outputs.

