# Opt-in typed graph bridge for two-equation systems

Reuse existing learned affine classification and rational arithmetic on a three-component register (coefficient of x, coefficient of y, and constant). Both sides of each equation are evaluated as typed DAGs before the declared subtraction plans send the six residuals to the learned 2×2 rank/pivot gate. This is a frozen composition test, not an independently trained parser or symbolic solver. A nonlinear subtree cannot get rescued by a later cancellation. Independent exact arithmetic is used only in the sealed audit.

Require 96/96 full outcomes per seed: all visited graph nodes, row residuals, system products, pivot and answer/parametric result, plus first refusal graph and node. Larger exact symbolic scopes and reused worksheets are outside this test. No defaults change.

## Result

**96/96 per paired checkpoint**, including all 12 expected structural/domain/width graph refusals. The remaining cases include exact certificates for general, degenerate and bounded systems. Around 31.2 seconds per evaluation and 207 MiB observed peak RSS per child. This establishes composition when fed *typed trees*, not automatic interpretation of text with two variables.

Separately try exact registered inputs using `python experimental_rational_system.py '[[1,1,5],[1,-1,1]]'`, representing x+y=5 and x−y=1. This returns x=3 and y=2, together with signed minors. A coefficient may also be a pair `[numerator, denominator]`. All-equation line results give a pivot coordinate plus the coefficient of the free coordinate on the left and a constant on the right.
