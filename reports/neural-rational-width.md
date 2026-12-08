# Widen rational registers only on overflow

Compare fixed 16, fixed 20, and 16→20 retry using the same two trained stacks. Input literals stay limited to 16 bits for all policies, and only a measured overflow may trigger retry. Compare full traces against an independent bounded oracle. New unseen valid/invalid formulas distinguish normal use, 16-bit overflow recoverable by 20 bits, and failure beyond the 20-bit ceiling. Previously scored failures remain an explicit diagnostic control. Pass only with exact 20-bit semantic behavior for both policies on every frozen case, no accidental fallback on non-overflow failures, and exact 16-bit behavior relative to its own bound. Report latency and retries; speed is not guaranteed and this is no new training.

## Result: correctness PASS, speed advantage not demonstrated

All 63/63 agreed with the independent oracle for each policy and seed (189 comparisons per seed). Retry restored all **16/16** new recoverable cases and **3/3** prior overflow cases. All **8/8** beyond the 20-bit ceiling were still detected; all other 12 semantic/lexical rejections remained unchanged. In total the retry answered 43/63 equations, versus 24/63 at fixed 16 bits. Fixed 20 returned the same exact traces and answers as retry.

All modes are measured in one interleaved run to reduce order bias. Fixed 16 took 5.86–5.87 s, fixed 20 took about 9.26 s, and retry 9.70–9.74 s. **Retry was 4.8–5.2% slower than fixed 20** on this stress panel, which was deliberately overflow-heavy (27/63 retries). No timing win, policy promotion, expanded literal scope, or change to defaults. Keep the overflow fix as an experimental option and test reuse of already-certified work at the measured replay boundary.
