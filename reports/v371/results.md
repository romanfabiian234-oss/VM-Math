# V371–V373: bounded Dot Cloud process survival and one-queue dispatch

## Independent process observation

Started one ordinary foreground Python command in Dot Cloud, with a 345-second external cap and a 330-second self-deadline. It sleeps between heartbeats; no network, detachment, keepalive trick, or heavy compute. The launching turn was ended after observing the initial record. A one-shot scheduled observation, not a queue and not triggered by a user message, arrived on a later turn. The original command was neither restarted nor touched before that observation. There was no intervening user message in the task DM.

| Event | UTC, Dec 11, 2026 |
|---|---|
| Original process start | 00:16:58.347520 |
| Pre-final handoff marker, not exact turn end | 00:17:02.523953 |
| Automatic observation wake recorded | 00:20:44.855200 |
| First reattachment journal read | 00:21:05.895111 |
| Original process completed | 00:22:28.351377 |
| Completion checked | 00:22:34.002477 |

22/22 expected heartbeats share the original process and code fingerprint. Six were written after the second-turn observer first read the log. Monotonic inter-marker gaps: 14.997841–15.002098 seconds; observed runtime 330.003845 seconds and local CPU time 0.068302 seconds. Original exit code 0. The reattached shell did not expose the same PID in its process view, despite a progressing same-process journal and later verified exit. No evidence of process restart or of a missed interval above the 15-second sampling resolution. This proves **bounded survival** across this turn ending, not indefinite runtime, cloud restart survival, or bypassing limits. No Dots allowance inferred.

## Existing dispatcher and result-routed handoff

Kept the existing queue runner, single coordinator lease and canonical state location. The expired journal was not mounted; did not reconstruct or replay it. Restored the one active ledger at the same location, with verified prior result lineage and only current packet admission. The current entry point uses the same POSIX session for job children with separate process groups for timeout control, verifies local executable SHA-256, enforces one worker, and keeps deadline, memory and disk protections. RSS stopping is sampled, not a hard kernel memory limit. Existing runner tests passed 12/12. Tests and real run used Dot Cloud only.

An actual result from V372 selected the V373 audit-sample branch and skipped the alternate low-yield diagnosis. No agent or scheduled wake intervened at that handoff. The source was the pinned [AllenAI DROP release](https://registry.opendata.aws/allenai-drop/): 26 provisional direct-difference roots and 108 threshold-count roots in the declared source slice. V373 froze a 12+12 passage manifest for text/units review; this is source admission only, not a model-quality result or proof of semantic independence. Manifests with output examples remain local.

- First dispatch after the ready receipt: 0.1287 s.
- First job completion → selected next start: 0.004224 s with no active job.
- Two job wall spans: 2.1041 s and 1.7530 s. Maximum observed child RSS 157 MiB.
- Queue drained at 00:22:43.367578 UTC: no active or pending jobs; it does not busy-loop. Successor needs actual evidence review, not more blind training. Idle after this marker must be measured from the next real launch.

The one workflow can run already prepared tasks consecutively and choose among preregistered checks. It does not generate new hypotheses in a shell, and the wake schedule is kept only for recovery, delivery and admitting new reviewed work. The 15:00 Seattle (23:00 UTC) deadline is unchanged.
