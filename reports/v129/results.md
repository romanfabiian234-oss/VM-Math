# V129: held table groups and matched capacity
Four new fits from scratch, 329 fit examples, 129 held questions, same initial
seeds as prior experiments but neither model reused earlier weights. The 15,603
parameter joint decoder solved **63 and 69 / 129**; the 15,671 parameter
independent decoder solved **53 and 56 / 129**. Both pass the preregistered
+3 threshold. Strict plan: 62/68 vs 52/55. Learned evidence retained every
operand on 118/129 for both variants: the effect is downstream from coverage
on this subset. Oracle input still leaves many unsolved, 65/73 vs 53/58.
This is an internal reserved table group from the same financial dataset;
it is not general performance on unseen word problems or a new external
corpus. Predictions are neural plans graded by exact fraction arithmetic.
Next verify on another corpus with physical labels and fix ambiguous percent
and operand cases before proposing anything as a general default.

First real process started **0.081 s** after the atomic ready submission.
The actual prior idle interval was **291.54 s** from last completion to start,
including the interval before a new session and the drafting/resource
preflight. The disk had 191 MiB before deleting 8,547,414 bytes of rebuildable
Python bytecode; no source, checkpoint or model was deleted. Max two processes.
The other pair started 0.0027 s after completion was observed.

[Preregistered rule](protocol.md) · [Measured start-to-finish log](queue.jsonl) ·
[Weights and resume checkpoints](../../checkpoints/v129-capacity).
