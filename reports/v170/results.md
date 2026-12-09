# V170–V173: splitting refusal and number selection did not transfer

Four 260-update scratch fits with matched parameter counts, data and sampling;
432 training rows and 240 held contrast cases. Exact whole-group success was
0/60 in both arms and seeds. No promotion. An always-abstain reference gets
120/240 downstream answers, 0/60 groups.

| Arm and seed | Held cardinality / 240 | Held pointer / 240 | Held answer / 240 | Forced rank / 120 unique | Unsupported number / 120 | Fit pointer / 432 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| joint-37 | 72 | 84 | 84 | 48 | 48 | 432 |
| joint-83 | 60 | 120 | 120 | 0 | 0 | 432 |
| factor-37 | 84 | 120 | 120 | 48 | 12 | 432 |
| factor-83 | 60 | 72 | 72 | 36 | 60 | 432 |

All arms used 6,872 trainable parameters. Unseen lexical entries accounted for
1884/3168 nonnumeric held tokens; this covaries with new structures and is not
a causal explanation by itself. The known-unique rank is a diagnostic only.
The actual end result uses a supplied threshold and deterministic arithmetic.
Paths are in [protocol](protocol.md). Control V173 reran inference only.

The first submission was rejected before any job admission because it specified
dispatcher-owned threads. The unadmitted packet was quarantined; the corrected
submission reached a real process in 0.068 s. Matched stages started 0.006–0.010
s after prior completion; after V172, preparing the evidence-driven V173
diagnostic took 21.55 s. The now-tested inbox check rejects both thread-flag
spellings before durable publication. No Work/Codex or paid compute.

Next discriminator: qualify diverse, natural revision histories with explicit
numeric evidence and annotation agreement before new training. In parallel,
a same-family lexical ablation could isolate vocabulary from structure but would
not prove natural transfer, nor justify scaling. Report eligibility counts
before investing in another model; do not tune on this held panel.
