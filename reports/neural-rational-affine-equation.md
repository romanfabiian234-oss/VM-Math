# End-to-end typed affine DAG equations

This is a no-retraining composition test. Two previously trained local models handle affine graph operations and the terminal equation, with the certified rational arithmetic stack in between. The input is two already parsed, bounded expression DAGs; no natural-language model or fallback runs. The new frozen panel contains 24 unique, 24 infeasible, 24 identity equations and 24 deliberately invalid graphs, with side swaps and two layouts. Acceptance requires 96/96 full equality **in each of two seeds**, including both available per-node traces, the residual sign and magnitude, exact solution, and the first refusal side and node. The oracle is used only outside inference.

## Result

Both paired checkpoint sets passed **96/96**. All eight cases of each failure mode (nonlinear product, variable divisor, zero divisor) were refused on the expected side and node. All 72 valid cases had exact traces and residuals. The 96-case evaluation itself took 14.17 and 13.80 seconds; 205 MiB sampled peak RSS per process. These are test observations on synthetic cases, not accuracy on unparsed expressions or free text. No weights were retrained or promoted.

The initial queue submissions exited before inference because the audit CLI did not accept the scheduler's thread flag. The second submissions added thread handling and passed the same sealed inputs, references and threshold; both failed submissions remain in the queue ledger.
