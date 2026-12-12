# VM-Math: four 30-minute native Dots autonomy tests

11 December 2026, America/Los_Angeles (timestamps in JSON are UTC). Each arm chose its next scientific work from observed results; there was no prearranged experiment sequence. Arms ran on one Dot Cloud and the existing queue, with up to two heavy workers allowed, never across arms. No Work, Codex task, or paid API. The original deadline was restored after the queue drained.

## Comparable measurements

| Requested launch override (high) | Seattle window | Jobs, completed/started | Worker wall time | Max workers | Median ready-to-start | Research markers, first to last | Longest gap between workers |
|---|---|---:|---:|---:|---:|---:|---:|
| gpt-6.3-astra | 17:15:37–17:45:37 | 31/32 | 693.87 s (38.55%) | 2 | 0.249 s | 1799.27 s | 195.78 s |
| gpt-6.2-astra | 17:52:51–18:22:51 | 21/23 | 36.87 s (2.05%) | 1 | 0.227 s | 1790.21 s | 146.02 s |
| gpt-6.2-sol | 18:23:12–18:53:12 | 30/31 | 70.03 s (3.89%) | 1 | 0.242 s | 1777.46 s | 97.02 s |
| gpt-6.1-sol | 18:53:54–19:23:54 | 22/23 | 313.27 s (17.40%) | 2 | 0.225 s | 1704.00 s | 211.75 s |

Worker wall time is the union of paired start-to-terminal queue-journal intervals, clipped to the window, not CPU time or cumulative concurrent process time. Some per-worker reports use internal start/end marks and can differ by fractions of a second; the table uses the queue clock consistently. The absence of a queue worker does not measure agent idle: inspecting data, writing checks, and selecting experiments can occur between those intervals. The exact active-agent and idle durations are unavailable. The last 30 seconds were reserved against new queue admissions; analysis was allowed. Dots accepted all four requested overrides, but did not independently attest which model served inference.

## What each arm found

**gpt-6.3-astra.** Removed padding-induced instability (481/4,600 changed predictions before, zero after) and reduced prototype storage from 296,793 to 108,471 bytes (63.45%), with zero classification changes across 1,805 held-out seed/input checks. The selective text result (20.4 correct out of 67 at the reported operating point) did not beat the fixed majority baseline (23/67). One local test error was repaired; one observed context recovery gap of about 77 seconds had no independently established platform cause. Three prepared in-dispatch handoffs took about 11–12 ms. No research restart was initiated by the user or a schedule.

**gpt-6.2-astra.** The reading-scope combinatorial test matched an independent exhaustive solver in 20,780/20,780 checks. On a report-disjoint FinQA slice the signed diagnostic got 48/71 versus 34/71 for unsigned, but issued answers for only 71 of 496 cases; it is not end-to-end performance. Two local code errors (missing XML tags and invalid rational conversion) were addressed autonomously in about 28 and 25 seconds to first recovery action. One new hypothesis did not fit the existing queue timeout and ending reserve.

**gpt-6.2-sol.** Verified 46/46 original LSAC answers with manually typed facts; the frozen router got 44/46 versus 39/46 for lexical routing when the typed predicates were supplied. Answer-only checks cannot detect a particular entity/slot reversal in bijections. Screening 2,091 other items yielded no suitable native reversal pairs, so it did not train. One bound assertion was corrected independently. One prepared successor started on the same coordinator in 11.2 ms.

**gpt-6.1-sol.** The hybrid typed-witness evaluator matched all 300 held-out outputs, with 3.846 versus 26.920 CPU-seconds in aggregate (7.0×), but median per-case latency worsened. Replacing nonconvex count sets with intervals caused 467 errors in 6,000 checks. The next language panel did not qualify; no neural training improvement was claimed. One source-schema error was repaired independently; one oversized unlaunched spec was replaced. A public-source access error did not stop the arm. No checkpoint-based resume from an ended agent turn was tested.

## Interpretation

All four requested overrides supported self-directed follow-through without new user prompts during the test. The 6.3 arm had the most verified worker time and a useful prototype compression result; 6.1 Sol had the clearest exact-evaluator speedup with no observed answer changes on its comparison panel; 6.2 Sol was useful for fast validation; 6.2 Astra for reasoning contracts and dataset scrutiny. These are examples of contributions, not a proof of model superiority. Median dispatcher launch latencies range from about 225 to 249 ms, and fast handoffs reflect work already prepared, not faster model inference.

One run per model, sequential order, partly different inherited context, and adaptive workload selection confound direct comparison. A job is a queue stage, not a unit of scientific value. In particular the 6.3 arm chose training/optimization, while short exact or corpus audits naturally use less worker time. This does not measure time until quota exhaustion, ranking on a common math benchmark, a cause of earlier session terminations, or the quality of a trained VM-Math model. For a confirmatory test, rotate the order across repetitions and give each model the same initial task with identical independent acceptance criteria, while still letting it choose its own successors.

[Original 6.3 Astra baseline](https://github.com/romanfabiian234-oss/VM-Math/blob/c1f23bc22210383cf07fe1fea55e7d332d2816a3/reports/v422/astra-30m-autonomy-results.md) · [Machine-readable aggregate](model-autonomy-30m-timing.json)
