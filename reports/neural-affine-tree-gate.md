# Learned routing for affine expression trees

Before training: two independent seeds (37, 83); one learned local transition for ops +, −, × and ÷, with existing checkpointed rational arithmetic supplying executed register steps. Acceptance requires 32/32 local decisions in both batch and singleton mode and 137/137 full expression traces for **each** seed, including failure location/reason and canonical coefficients at every intermediate node. The sealed held-out suites contain 9 crafted, 64 structurally nested and 64 mixed cases. Negative cases include variable and zero divisors, nonlinear products, and overflow even if a later operation would cancel it. A product after cancellation to zero is accepted only if the previously evaluated subtree is exactly affine. The reference is used only for offline evaluation. Typed expressions are not natural-language problems.

## Result

The 392-parameter gate reached 32/32 batched and 32/32 singleton decisions for each seed after 410 AdamW steps. All 137/137 independently referenced expression traces per seed matched, including 716 preceding or successful node records, with zero false accepts across 40 expected refusals. Each parallel process used 271 MiB sampled peak RSS; the clock time from queue start to both completions was about 15.5 s. The portable weight and AdamW files for both seeds round-trip exactly to the native training checkpoints.

The validation changes tree structure and numeric inputs but not the 32 local feature combinations. This establishes tested composition of known local decisions, not generalization beyond the grammar. In particular, this is rational affine computation, not symbolic simplification of arbitrary nonlinear expressions. No change to the default model.
