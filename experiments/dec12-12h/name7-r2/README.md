# Name7: terminal supervision for typed register binding

The learner recovered the relevant two of three request roles and their finite arithmetic from terminal answers. A supplied equality test links a request name to candidate registers. What is learned is **whether to favor that link over position**, not how to compare strings. The name alphabet changes entirely at evaluation. This is a closed typed language, not natural prose.

## Reproduce

Keep sibling `stack7-r2/d12xar_stack_data.py` for shape enumeration and hashes. Run from this folder:

```sh
export PYTHONPATH="../stack7-r2:${PYTHONPATH:-}"
python3 -B -m unittest -v test_d12xar_ssa_compile
python3 -B d12xar_ssa_replay.py
# Optional: 18 new deterministic CPU fits, PyTorch and NumPy required
python3 -B d12xar_ssa_replay.py --fit
```

The first two commands require just the standard library. The default replay verifies generated split hashes, identification and the exact comparator. The optional mode refits with the registered schedules. Timings and floating-point results can vary. The original 18 archived states and all 189 complete metric dictionaries across seven methods were checked using the portable loader before release. No weights or raw predictions are included.

## Contract and what can be identified

A program begins with an ordered bank of unique names and opaque seven-valued contents. Each new instruction requests three different earlier names, selects two according to its opcode, applies an opaque operation, then appends a fresh immutable name holding the result. Reuse across instructions is legal. There is no shadowing: missing names, duplicate definitions, repeated arguments in one instruction, out-of-range IDs and unset forward references fail validation. The last write is the answer. Arithmetic is addition, subtraction or multiplication in a relabeled field of seven elements. The nine opaque opcodes cross three functions with the three possible pairs. Earlier **request index** means left operand, independent of bank order. Without that convention a transposed table could absorb an order swap.

Training supplies only programs with 2, 3 or 4 instructions and one final answer. For every opcode all 343 input triples occur in paired contexts: the first reduction is followed by one versus two applications of the same unknown additive shift. Repeated terminal pairs σ(r), σ(σ(r)) determine a bijection on the shared seven IDs; its inverse reveals each triple's primitive result. For each operation exactly one pair suffices to explain all 343 results, since each of its two inputs matters somewhere and they vary independently. This deterministic control has access to the context protocol and matching convention. It is not a general program synthesizer. The neural learners are **not** supplied the pairings or internal values. TRAIN has 5,376 examples per length per seed, answer-balanced by length. Anchor coverage creates a known bias toward request pair (0,1); frequencies are in the summary, not assumed uniform.

The primary address score for request r and earlier register i is

    λ · [same name] + β_r · i/(width−1).

Only equality, position, numeric token IDs, opcode and record structure enter. λ starts at +1, β at zero. This is a positive prior on equality, not discovery from scratch of the equality operation. Each request obtains a distribution over register values by softmax pooling. A separate three-way softmax per opcode mixes the outer products of the possible ordered role pairs. The transition tensor has 9 × 49 rows of seven logits. Only final negative log probability is optimized. It is a marginal approximation; for DAGs it does not retain correlations. For example, if U is uncertain uniform and V=U+0, their exact difference is always zero, but independent uniform marginals would give it probability 1/7.

The **absolute** ablation replaces equality by a marker at absolute index r, preserving the parameter count and prior. **Cue** fixes the first two requested operands and learns the address and table. **Lookup** grants exact name resolution but learns the relevant pair. **Role** grants the pair but not the address. **Granted** supplies both. Every neural method uses the same 2,880 updates, 20 epochs and 8,709,120 input fields per fit, batch 112, no decay, AdamW at 0.1, gradient norm cap 1. Input fields count literal name and instruction fields, not byte-pair tokens. No matching of FLOPs is implied.

## Exact evidence and limitations

All three seeds passed the frozen gates. The primary model got 9,408/9,408 joint and deep records, 1,512/1,512 records reusing an intermediate, all 1,512 changed pairs complete, and all 1,512 equal-value neutral pairs complete. Direct triple probes gave 9,261/9,261. Each model had 441 strictly winning primitive cells, all nine role modes correct and λ > max |β|. Lookup, role, granted and deterministic identification tied all these terminal results. No improvement over those stronger controls is claimed.

* Joint 3/4 require new selected-dependency skeletons and distinct selected leaves versus repetitions in training. Deep 6/10 change length too. The selected graph is used only to establish the split, never as an input. Reuse8 has a specific fan-out pattern, not a general DAG benchmark. Each primary graph shape is balanced across terminal labels.
* Effect6 changes only two **definition names**. Numeric entries, read requests and opcode sequence stay fixed. One swapped name supplies a relevant input, the other a distractor; each is read exactly once. Every opcode and selected side has 28 such pairs per seed. A changed answer is required, so effect frequencies cannot be inferred. Absolute position alone is structurally unable to solve both members: 0 complete changed pairs. The first-two cue got 16/1,512. Neutral pairs swap different names with equal displayed values instead.
* Coherent renaming of all writes and reads preserves all equality tensors. Across all 18 models the corresponding output arrays were bit-identical, by construction an invariance check rather than new evidence of accuracy.
* Independent verification reproduced 48,384 training labels, 19,992 panel labels, 18 model snapshots with fixtures and 162 matrices (1,228,626 log probabilities). A separate presealed interface check refused 22 malformed examples and accepted the distinct-name/equal-value reuse control. This tests the supplied parser, not learned syntax.

## Cost on this CPU

Median wall time in milliseconds for the same 3,136 primary records, three warm repetitions after an initial pass with rotated order. Includes validation, neural packing and argmax, excludes archive loading. One numeric CPU thread. These are descriptive ranges over seeds, **not** an efficiency gate. Exact timings are in the summary.

| Method | Fit seconds | Warm pass, ms |
|---|---:|---:|
| Binding | 8.17–9.44 | 79.3–87.2 |
| Exact lookup, pair learned | 6.74–6.89 | 64.1–73.4 |
| Both supplied | 5.63–6.25 | 64.0–72.2 |
| Checked discrete compiler | after fit | 43.9–50.5 |
| Exact context induction | no fit | 25.1–30.0 |

Context identification took 15.8–24.2 ms. Certification and compilation took another 11.8–13.5 ms after identification, excluding neural training. The discrete compiler also calculates diagnostic counters. These are different implementations, not a claim about intrinsic complexity. Prefer direct identification under its strong assumptions.

## Why hard correctness does not imply universal soft correctness

The strict inequality λ > max |β| forces the correct address to be the unique maximum for every valid width since normalized positions span [0,1]. Verified hard pair choices and transition rows then prove the resulting 450-byte code correct by induction over immutable writes. The byte count excludes parser, name bank, interpreter and packaging.

For ideal real arithmetic the verifier uses e_T ≤ 6 exp(−m_table), e_P ≤ 2 exp(−m_pair), and e_A ≤ (w−1) exp(−λ+max |β|). A write has wrong mass at most the sum of its two intended input error bounds plus e_T+e_P+2e_A. Recursive accounting counts repeated ancestors wherever reused, not once per graph. Conservative rational exponential bounds give final errors below 0.0064 on all measured panel records. This is not a floating-point guarantee.

There is no all-width soft guarantee. Construct w distinct names, one with exceptional value x and the rest with b. A single instruction genuinely needs x in its first selected role, and b otherwise. Under normalized bounded position logits the exceptional address receives mass at most exp(λ+max |β|)/(w−1) per request. Regardless of pair choice, the soft output concentrates on T(b,b), which differs from T(x,b) in each recorded example. The verifier chooses a sufficient integer width by an exact rational upper bound on the exponential and checks that twice the bound on exceptional mass plus e_T is below 1/2. The illustrative widths 65,927,720, 51,992,026 and 54,588,305 are within the declared integer name space. These are **symbolic counterexamples**, neither minimal widths nor allocated or timed experiments. They do not affect the checked hard mode.
