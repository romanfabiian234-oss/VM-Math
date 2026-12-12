# Stack7: terminal-only learning on unseen expression trees

**What worked.** In a formal arithmetic task with opaque symbols, a learned finite operator table under a *supplied postfix stack* got 9,408/9,408 final answers on the four primary panels pooled over three seeds. The same parameter count and input with a FIFO memory got 2,299. Both recovered every isolated primitive. This tests learned finite transitions and their composition with an explicit wiring prior, **not** learned parsing, natural language, unseen operations or general mathematical reasoning. A deterministic identification algorithm tied the neural stack and was faster when the paired context structure was known.

## Run

Python 3.10+ standard library for split, compiler and exact-induction checks. Synthetic data only.

```sh
python3 -B -m unittest -v test_d12xar_stack_compile
python3 -B d12xar_stack_replay.py
```

To refit all fifteen models, use a CPU environment with NumPy and PyTorch (the archived versions are in `summary.json`):

```sh
python3 -B d12xar_stack_replay.py --fit
```

The refit prints per-panel counts, timings and compilation checks. It does not train on the isolated primitive probes. Archive loading and corpus construction are outside the original warm measurement. The non-fitting command rechecks generated splits and the exact deterministic comparator, **not** learned performance. The archived tensors and forecasts were frozen and independently audited, but this package contains only source and aggregate evidence with hashes. Portable replay of the original states matched 1,134 metric fields. New library versions, platforms and runs need not give identical floating-point values or timings.

## Task

An input is a flat postfix word. IDs 0–6 denote a random relabeling of the seven residues, also used for output. IDs 7–9 denote addition, subtraction and multiplication mod 7 in randomized order. Both assignments vary by seed. The operation symbols are opaque, but leaf vs binary operator is given. In the standard grammar, a leaf pushes its ID; each operator consumes the rightmost two values, older first, and appends one answer. A well-formed complete word leaves exactly one answer. FIFO uses the oldest two instead. The learners receive just input IDs, arity and one terminal ID, **not** intermediate answers, paired-example labels, the arithmetic table, integer ordering, or a teacher algorithm. No pretrained weights.

There are 6,048 distinct training words per seed, 2,016 for each of 2, 3 and 4 operations. Every length has 288 examples per answer. Training root splits are 0 versus n−1 internal nodes in either order. For three and four operations, training words always repeat a leaf ID. No isolated one-operation example is supplied. All 147 ordered binary cell types occur internally, at least 71 times per paired training corpus. These counts use trusted arithmetic for auditing only. The task is **not** unseen-cell generalization.

* **Joint 3/4:** the root instead has 1+1 or 1+2 child operations. Every leaf is distinct. Thus the unlabeled binary skeleton and the ordered equality pattern of the leaves are both absent from training, including the replacement variant. New patterns are measured up to relabeling of the leaf values. Each panel has 784 words per seed.
* **Deep 6/10:** 28 sampled distinct shapes at each length, 28 balanced inputs per shape. Here shape and pattern novelty follow in part from length. Depth here refers to longer compositions; tree height need not equal operation count. No additional extrapolation claim about arbitrary grammars.
* **Controls:** held shape with familiar equality pattern, and familiar shape with new equality pattern, are scored separately. Answer frequencies are balanced within every evaluation skeleton. All four primary panels also report nonzero, mixed-operator and FIFO-sensitive subgroups.
* **Algebraic collisions:** different syntax can implement the same function. Replace each leaf *occurrence* by its own variable in left-to-right order and expand the expression over the field. Disjoint subtrees make this polynomial multilinear. Such reduced polynomials coincide as ordered-variable functions iff their coefficients coincide (the univariate root bound, applied successively). Novelty is checked against both training variants. This is not quotienting by arbitrary input permutations. Of 4,704 joint trials, 1,186 meet the stricter new-polynomial criterion. All 4,704 longer trials have new arity. An independent Boolean-cube Möbius check validated the keys. This split is generated and finite, not an independent natural corpus.

## Models and controls

The LIFO network has 3 × 7 × 7 × 7 = 1,029 logits. Each row is normalized over seven outputs. Leaf distributions are one-hot. The new distribution is the sum, over left/right values, of their probability product times the relevant operator row. Terminal negative log likelihood trains each table through the tree. The parser's address calculation knows arity and memory discipline, not operator meanings. FIFO changes only the wiring. The unpaired LIFO control replaces the 294 designated paired-context observations one for one with other expressions matching skeleton, length, terminal class and batch index. Equality patterns of the individual replacement rows need not match. Unpaired LIFO tied the main result, so **no observed gain is attributed to the interventions**.

The two full-attention models have sinusoidal positions plus arity and prefix stack-depth features, no reduction links. The smaller has width 8, one layer, two heads and feedforward width 32 (1,031 parameters). The larger has width 32, two layers, four heads and feedforward width 64 (17,703). The attention controls are limited training recipes, not impossibility results for Transformers. All runs used batch size 112, 24 epochs, 1,296 updates and 1,016,064 tokens with the same schedule for each seed. AdamW with zero decay, gradient norm cap 1, no dropout, CPU float32. Fixed learning rates by architecture: 0.1 for tables, 0.003 and 0.0015 for the two attention models. Neither FLOPs nor learning rates are matched.

| Method | Primary correct / 9,408 | Parameters | Warm batch-112 median range by seed, seconds* |
|---|---:|---:|---:|
| LIFO | 9,408 | 1,029 | 0.0258–0.0292 |
| FIFO | 2,299 | 1,029 | 0.0257–0.0299 |
| Attention 8 | 1,596 | 1,031 | 0.0382–0.0484 |
| Attention 32 | 1,582 | 17,703 | 0.1097–0.1237 |
| LIFO, anchor replacement | 9,408 | 1,029 | 0.0259–0.0294 |
| Exact paired induction | 9,408 | not fitted | 0.0026–0.0028 |

*One complete pass over 3,136 primary inputs per seed, **not** time per batch. Five rotations of neural arms, including packing and forward evaluation only, one CPU thread. The exact comparator was timed after neural arms in each rotation, without reconstruction cost. Not a latency guarantee. Raw repeated times are retained in the summary. The main LIFO training clocks per seed were 2.02, 2.33 and 1.99 seconds, versus 9.56, 9.67 and 9.18 for Attention 32.

Approval thresholds were set before fitting: every seed required 147/147 direct cells, at least 95% on each primary panel with every class at least 90%, at least 90% over the new-polynomial joint subset with ≥70 such examples per joint panel, plus ≥20 percentage points over FIFO and both attention controls separately on joint and longer pooled panels. The separate cost gate required no more parameters than Attention 8 and at most twice the Attention 32 training and warm times on every seed. These gates passed. No threshold required beating the unpaired control or the deterministic comparator.

## Identification, gauge and two different proofs

**Context identification.** For every primitive prefix (ordered pair and operator), two training words append the same right context once or twice. The context is a fixed leaf followed by one operation, implementing a nonzero additive shift under the hidden labeling. Let the unknown primitive answer be r and the unknown context be σ. The two terminal labels are σ(r), σ(σ(r)). Their pairs cover all seven input symbols and determine a bijective σ. Hence the predecessor of the first observed label under σ determines r. This identifies the deterministic transition table in the specified seven-symbol, same-carrier, ordered-argument model. Pairing and identification of the context are granted to this comparator. The learned models are not given those pair links. There is no uniqueness claim for an arbitrary hidden-state learner. Changing the symbol vocabulary can conjugate the algebra; scoring uses the observed leaf and output IDs, not internal embeddings.

**Hard compiler.** On each of nine fitted memory models the stored-logit first maximum was unique and every one of the 147 table entries matched the independently reconstructed operation. A compiled payload needs 147 bytes for the transition IDs only, excluding interpreter, vocabulary and any packaging. A leaf returns itself. If two child subexpressions give their intended symbols, a correctly wired reduction returns their intended parent by the verified table. Structural induction proves correctness of that hard table for any well-formed postfix expression under the specified stack convention, subject to resources. The claim concerns these tables **after** verification. Hard FIFO with the same transitions got 2,271/9,408, isolating the consequence of wiring. Soft FIFO differed from its own hard counterpart in 952 cases, so its errors are not all explained by changing the stack discipline.

**Soft model.** For a minimum row gap m in stored logits, round m down to the nearest 1/1024. The 24th positive Taylor partial sum L at the rounded value is a rational lower bound on exp(m). At most 6/L probability mass goes to a wrong output when both child values are correct. A tree with n operations therefore has total error mass at most 6n/L by a union bound. If 12n < L, the correct answer has probability above 1/2. For the three paired LIFO models this conservative argument covers 710, 814 and 829 operations respectively, using exact rational calculations on stored binary logits and **ideal real** forward arithmetic. This is not a claim about rounding, underflow, unbounded soft recursion, malformed input, or any other syntax. The unbounded-length statement applies only to the checked hard interpreter.

## Evidence boundary

Independent scoring verified 15 archived states with training fixtures and 135 complete forecast matrices (653,415 log probabilities) before computing metrics. Its independent score receipt has SHA-256 `e0dd0bf951eabc6ed0cd084f114098def2bede50974522df163ff602a428dd79`. All replacement-control decisions agreed with the main stack in the measured panels. Hashes tie these aggregates to that run, not to distributed weights. No natural-language or out-of-grammar transfer test is inferred from these results.
