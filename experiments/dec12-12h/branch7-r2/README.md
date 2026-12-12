# Branch7: choosing a payload by comparing two computed values

A 15-parameter rank head learned a hidden order and four comparison rules on a seven-symbol **formal** task. A deterministic transitive closure comparator matched it. Arithmetic and syntax were supplied to both. This is evidence for the rank bias versus a free lookup table on a deliberately sparse comparison graph, not for learning arithmetic, interpreting language or outdoing exact methods.

## Run

Keep `../stack7-r2/` with the original `d12xar_stack_data.py` and `d12xar_stack_compile.py`. In this directory:

```sh
export PYTHONPATH="../stack7-r2:${PYTHONPATH:-}"
python3 -B d12xar_branch_replay.py
# Optional: 12 fresh CPU fits, PyTorch and NumPy required
python3 -B d12xar_branch_replay.py --fit
```

Default verification uses only Python: reconstruct the prior hard arithmetic table by context induction on the earlier Stack7 training sets, check it against the SHA of the original compiled LIFO table, regenerate all splits and verify the exact comparator. The recorded run used the original compiled table, common to every arm, not supplied intermediate labels. The optional refit uses the registered batches and initialization and reports per-seed gates, including failures. Timings and floating arithmetic can vary. Original state tensors and forecasts are not distributed. Their hashes, source and split hashes, timing and original scores are in `summary.json`. No external data required.

## Design and identification

A query is (comparison token, left expression, right expression, yes payload, no payload). The expressions are well-formed postfix programs in a relabelled 7-element field. **The order is an unrelated hidden total order**, not an ordered-field structure. The payloads are distinct. Observing a final symbol therefore reveals a binary decision, including on equality. It supplies neither a rank nor an internal trace. Training input generation does not depend on the selected direction, order or predicate assignment within the chosen support design.

Per seed: 10 observed unordered edges in both directions, 7 equality cells, 4 opaque predicates (strict and inclusive in each direction); 108 triples × 14 examples = 1,512 training expression pairs of two operations per side. The same 11 unobserved unordered edges in both directions for every predicate are tested at three and six operations **per side**, 88 triples × 14 examples per length. These 88 cells recur across lengths; do not treat thousands of prompts as independent unseen laws. Novel twins reverse evaluated operands while preserving both first leaves, operation streams, shape, literal multiset and payloads. Separate equal, mirror, strictness-no-op, seen-edge and direct 196-cell probes are included. Terminal classes are balanced jointly with branch truth on every generated panel except the direct canonical cell sweep.

Support is not a random comparison graph. A pre-fit structural search required a strict normalized win-rate inversion on a missing edge at distance at least three, while retaining every adjacency and multiple compatible orders. The registered graph admits 24 support-compatible orders, 12 each way on each withheld edge. With training labels, exhaustive independent enumeration leaves exactly two parameterizations: reverse all ranks and all comparator directions together. For each opcode the observed directed relation contains the full adjacent chain; transitivity determines the rest. Equality queries distinguish strict from inclusive. This identifies behavior, not a utility scale. The rank score is slope × (right utility − left utility) off diagonal, and an independent tie logit per opcode on diagonal. A score of zero takes the false branch. All held cells of the free matrix retain their initial zero.

## Results

All three seeds passed the preregistered quality gates. The rank head chose the right payload on 7,392/7,392 novel presentations, 3,696/3,696 complete reversal pairs, and every probe panel. Exact closure and the granted predicate tied it. Recovered rank gauges were reversed, matched, reversed (seeds 1543, 2473, 3517). Independent scoring replayed all 12 original states, 84 complete vectors and 79,632 binary logits bit-for-bit before computing results. A separate check of the portable code on those states matched all 210 arm-by-panel reports.

| Method | Rank gaps 3–6 | All held gaps 2–6 |
|---|---:|---:|
| Learned rank, closure, granted (each) | 5,376/5,376 | 7,392/7,392 |
| Normalized observed wins | 4,704/5,376 | 5,376/7,392 |
| Free matrix, first-leaf, opcode-only, always yes or no (each) | 2,688/5,376 | 3,696/7,392 |

Literal-ID order with best observed orientation obtained 3,360/5,376 at gaps 3–6. All 672 strict long-distance normalized-rate inversions were resolved by rank. These stress-test gains are conditional on graph selection. Seed-paired fits each used 864 updates of 84 examples; rank took 0.480–0.501 s per fit on one CPU thread, versus 0.379–0.411 s for the free 196-parameter matrix. Timing includes input encoding and optimizer work, excluding state serialization and independent scoring. No speed gate, inference benchmark, latency advantage or deployment change. For this exact contract the simple closure baseline suffices.
