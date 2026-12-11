# V380–V383: grouped-event control and chronological-source gate

## New source folds, no fit

- **V380–V381:** Comparison on passage-hash fold 2 of the pinned [DROP](https://registry.opendata.aws/allenai-drop/) train source, excluding normalized developer-set passages. Eight scoped synthetic parser checks passed. The old single-tail parser answered 17/25 author questions and agreed on 14; the grouped/stricter clause parser answered 18 and agreed on 15. The 17 shared answers were identical, so there was **no paired correction**. The sole extra answer is coverage under a modified rejection rule, not proven benefit from grouped measurements. Do not promote this parser or repeat the same fold.
- **V382–V383:** A different fold (3) and target (chronological first/last binding) supplied six endpoint retrieval passages and zero endpoint comparison passages under the predeclared screen. The gate was eight per family. The dispatcher chose source-shortfall diagnosis; no fit and no model-quality claim. Do not relax the gate to make this branch pass. Use a different author source or a distinct evidence family for the next test.

## Bounded scheduled recovery

The automatic 01:00 UTC wake was recorded at 01:01:00.582226 UTC. The queue was empty at inspection, and the first new task started at 01:01:46.363405 UTC. The real observed time from prior completion to new dispatch was 1503.552 s, of which 45.781 s was after the wake. This is a measured gap in experiments, not a measurement of Dots capacity. Once the first packet was ready, it started after 0.136 s, then selected the no-change check with a 0.003784 s handoff. A new packet was then prepared in 29.860 s with no active experiment; ready-to-start was 0.096953 s and the selected successor began after 0.004304 s. Both alternate routes were skipped exactly once. Current canonical ledger: 12 complete, four intentionally skipped, zero failed/pending/running.

Only one Dot Cloud worker, no Mac or Work/Codex. Raw source questions, witness lists and local journals are not included. Cutoff unchanged.
