# Packed exact count-state solver: replicated opt-in release

This improves the typed shared-witness evaluator, not a learned language model. The existing default and the previous opt-in bundle are unchanged.

## Exactness and mechanism

Each row count is packed into a field of width `(number_of_columns+1).bit_length()`. A count never exceeds the number of processed columns, so addition of a binary column increment cannot carry into the next field. State order, exact nonconvex quota membership, transitions, resource-budget decisions and tie witnesses are preserved. No quota set is replaced by its interval hull.

The test compared 12,000 complete old/new DP result dictionaries, including witnesses and budget refusals, 5,091 independent full-world checks, and 2,000 public policy results. All passed. An isolated seven-file Python-standard-library package passed nine CLI/certificate/unknown/tie/extreme-input tests.

## Frozen independent CPU replications

Both batches contain 600 untouched synthetic typed instances, three repeats per API, randomized API order, and median repeats per case. The same default gated routing is used for the sealed stable and packed APIs.

| Metric | Seed 120501 | Seed 120502 |
|---|---:|---:|
| Aggregate vs historical | 3.1196x | 3.4578x |
| Case-bootstrap 95% interval | [2.3527, 3.4778] | [2.3615, 3.7844] |
| Median paired vs historical | 1.6583x | 1.6214x |
| Faster than historical | 577/600 | 571/600 |
| Aggregate vs earlier sealed stable | 2.7742x | 3.1082x |
| Median paired vs stable | 1.0265x | 1.0441x |
| Historical sampled p99 | 102.14 ms | 97.50 ms |
| Packed sampled p99 | 36.38 ms | 21.64 ms |
| Historical observed maximum | 1.6179 s | 3.4705 s |
| Packed observed maximum | 0.4286 s | 0.8441 s |

All 1,200 case answers/statuses match across historical, sealed stable, and packed APIs. This is not an all-quantile guarantee: in seed 120501, packed p95 is 3.5757 ms versus stable 3.4882 ms. Sampled p99/maximum and case bootstraps are not hard latency bounds.

## Reproduction and scope

See `d12s_packed_manifest.json` for exact seven-file hashes and `d12s_packed_README.md` for use. Full receipts are `d12s-packed-dp-test.json`, `d12s-packed-serving-a.json`, `d12s-packed-serving-b.json`, and `d12s-packed-bundle.json`.

Standalone: `python -B d12s_packed_selftest.py`. Full project research entry: admit `d12s_packed_dp_test.py` or `d12s_packed_serving.py --seed 120501` through the existing canonical experiment ingress, not a second queue.

No neural accuracy, text interpretation, model-size, perpetual autonomy, globally bounded wall-time/RAM, or platform/model-identity claim follows. Existing enumeration budgets apply per stage; a bounded unknown is not infeasible. The interval laminar-flow certificate producer and independent verifier are unchanged. Nonconvex/crossing optimality-certificate backends remain explicitly unsupported.

A separately versioned suffix-preprocessing hypothesis is not part of this sealed release.
