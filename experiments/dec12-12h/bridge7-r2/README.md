# Bridge7: when a correct pair of modules still fails

Two **previously trained, then hard-compiled** programs agreed exactly with their earlier reference tables. That did not identify how to connect them for a new synthetic task. The learned interface failed both preregistered gates. An exact graph solver was simpler and correct on the noiseless contract. No language task, accuracy gain on natural math, speedup or deployment change is claimed.

## Reproduce

Use Python 3.12 with the existing sibling [Name7](../name7-r2/) and [Stack7](../stack7-r2/) directories. No downloads or other data are needed.

```sh
export PYTHONPATH="../name7-r2:../stack7-r2:${PYTHONPATH:-}"
python3 -B d12xar_bridge_replay.py
python3 -B d12xar_bridge_width.py
python3 -B d12xar_bridge_distance.py
# Optional: 27 fresh small fits (recorded versions NumPy 2.5.5, PyTorch 2.8.0+cpu)
python3 -B d12xar_bridge_replay.py --fit
```

The default replay reconstructs the 450- and 147-byte compiled payloads by symbolic induction from each sibling's original TRAIN generator, checks all 597 bytes per pair by SHA, regenerates the inputs and validates the 5,040 bijections and graph control. The study used the actual six trained archives; the independent check recompiled them. The symbolic replay is a byte-equivalent reconstruction, not a claim that these archived weights are supplied. Optional refitting is not an assurance of bit-identical results. The released metric functions were checked against all 33 archived views. See [preregistration](d12xar_bridge_protocol.md), [proofs](PROOFS.md) and [aggregate receipts](summary.json). No per-case outputs or fitted weights are distributed.

## What was exposed?

Name7 (A) executes two immutable-register programs. Their terminal symbols i and j pass through **one unknown bijection** to Stack7 (B). B combines the two mapped symbols, then adds a known offset. Only the final B symbol is observed. Both compiled programs, the interface type and output alphabet are given; the task bijection, internal labels and intermediate traces are not supervised. Three predetermined pairs of compiled laws, each with a separately sampled task bijection. The unique arithmetic-table isomorphism can already be recovered without observations; it was *not* the intended task map in any of the three cases.

TRAIN: two operations per A program. Six consecutive differences constrain the bridge up to a common translation. A seventh difference closing the cycle adds no information. A sum closing the same cycle instead fixes the map. Seven output offsets per edge give 42/49/49 presentations but only 6/6/7 independent constraints. We fit all three regimes separately.

Novel: the 28 ordered source pairs outside the cycle and its reverse, four partners per symbol per side, with each of three B operations and seven contexts. Each length (6 or 10 A operations) gives **588** terminal checks. These are paired views of the same interface cells, not independent new equations. Other diagnostics used equal-ID inputs, first-step binding swaps with changed and unchanged outputs, and coherent renaming.

## Results

| Identified view, correct of 588 per length | World 1 | World 2 | World 3 |
|---|---:|---:|---:|
| Unary scores over permutations | 238 | 210 | 238 |
| Independent source-row probabilities | 210 | 182 | 224 |
| Template lookup | 63 | 84 | 84 |
| ID identity | 70 | 56 | 210 |
| Field isomorphism only | 56 | 140 | 84 |
| Exact intersection or path propagation | 588 | 588 | 588 |

The permutation fit selected **zero of seven correct marginal modes in each world**, even though all 126 changed pairs and 126 neutral pairs were correct per world under subtraction. A successful contrast can mask a wrong global coordinate. No specific credit for bijectivity.

In the two ambiguous views per world, a uniform prior conditioned on exact compatibility gives one possible difference, seven sums, and four products (not equally likely). The raw permutation fit put at least 99.8% of mass on compatible worlds, yet its 95% sets answered **every** unidentifiable sum and product with one symbol (392/392 per view). Maximum TV was roughly .857. A separate, preregistered *structural* control, averaging its distribution over all seven translations, recovered all 588 support sets in each view with worst TV below .0013. This is not learned calibration. Exact support gating alone returns unique differences and refuses the rest.

## Why? What to do instead?

Under one identified map the architecture is expressive enough. Across all three fits, 99.2–99.9% of mass concentrated on a **pair of wrong maps**. Of seven observations, four fit both, two fit only the first and one fit only the second. Their restricted optimum is a 2:1 mixture; the frozen loss sits close to this value. This does not prove a local minimum. The objective multiplied separate marginal probabilities instead of requiring the same latent world to explain the group.

Under unresolved translation, the limitation is deeper. A single unary permutation law necessarily misses the prescribed endpoint-TV target. Even three such laws in one query-independent mixture cannot pass. **Four suffice by construction**, not by training. This is a finite theorem for this support only. See [proofs](PROOFS.md), including duplicate evidence, a shared-reading false acceptance and a false-but-consistent answer.

One CPU thread; nine fits per arm. Median fit times (320 full-batch updates): 142 ms permutation, 97 ms independent, 80 ms template. Median materialization of 147 seven-way outputs: 7.13, .70, .06 ms. For the exact route, median preparation of observed constraints .90 ms, graph solution .109 ms versus enumeration 1.96 ms, reference distribution materialization 1.09 ms. Paired frozen module compilation with certificate checks was 12.6–13.9 ms excluding archive reads. These are staged component measurements, not a warmed production benchmark; no end-to-end latency claim.

