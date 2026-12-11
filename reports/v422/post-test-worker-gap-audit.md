# V669: VM-Math worker continuity after the two-hour test

Separate 6h30m observation: 2026-12-11 08:00–14:30 UTC (00:00–06:30 Seattle). This does not change the original V422 result. Only the existing VM-Math dispatcher's closed worker intervals are measured, not agent attention, all cloud processes, exact CPU time, or unlogged work.

- 188 fully matched worker intervals: 172 complete and 16 failed. Union across overlapping jobs: 612.652s (10m13s, 2.62% of the window). Independent event-sweep reconciliation gave the same union, maximum two logged concurrent workers. Outside those closed spans: 22,787.348s (6h19m47s).
- Nine internal gaps were at least ten minutes; longest was 1,947.432s (32m27s). 159 internal gaps totaling 20,989.242s had a next-start idle duration matching the independently calculated gap and reported the preceding coordinator stop as research_frontier_exhausted. This is evidence of **no admitted next computation when that coordinator stopped**, not attribution for all elapsed time in the gap or proof that the agent did nothing. Two very short gaps totaling 0.022s could not be attributed; 1,798.084s of window-edge gaps were not attributed by this method.
- Logged worker coverage was zero in the 08:30–09:00 and 10:00–10:30 blocks. Zero coverage is not evidence that a nominal scheduled event failed; the available run history is not a complete delivery proof.
- Exactly two explicit local budget-stop events in this observation (per-job timeout and RSS). They were not provider events and do not explain the older V416 disappearance. No provider session-end or quota evidence was collected by this audit.

Conclusion: the reserve schedule restarted real work, but it did not maintain worker continuity. Most measured uncovered time followed a recorded empty eligible frontier. This evidence supports an operational discontinuity, not a platform-wide limit or complete causal explanation for why the agent was not active between turns.

[Original two-hour test, separately measured](agent-autonomy-results.md).
