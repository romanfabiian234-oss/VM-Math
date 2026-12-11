# An eligible ready inbox packet is not proof of a live dispatcher

This follow-up is separate from the [V422 two-hour window](agent-autonomy-results.md). Two December 11 jobs were prepared, validated, durably published in the **same** queue's inbox and eventually started after existing backup wakes. The party that publishes a proposal does not keep the coordinator alive or trigger a new one.

| Experiment | Published UTC | No-coordinator inspection UTC | Logged start UTC | Publish-to-start |
|---|---|---|---|---:|
| V689 | 20:03:06.325 | 20:03:37.460 | 20:31:15.288 | 28 min 08.963 s |
| V691 | 20:31:53.504 | 20:32:27.345 | 21:01:19.462 | 29 min 25.958 s |

The persisted pending and running counts were both zero at the inspections because the ready inbox had not yet been imported. That would not justify saying there was no ready work. Approximately 5 ms separates the start journal event time from the moment captured internally as the start for each worker. Each earlier boundary was recorded as frontier exhaustion. That correctly describes the preceding dispatcher exit, but not the entire ensuing pause.

**Mechanism:** publishing writes an immutable ready packet and yields. The dispatcher reloads that inbox while running, but exits when no active or eligible work remains; it does not wait forever for an external producer. A snapshot obtained from the existing inspect path reports the persisted queue and worker locks, not unimported jobs. Existing isolated tests confirmed live-reload, in-flight inbox pickup, and frontier explanations (five tests passed). Three stale inbox fixture cases initially failed because their fixtures omitted currently mandatory job budgets; all three passed with only fixture metadata added in an isolated test copy. No production code, queue state or settings were changed during this audit. The test does not measure VM-Math work or Dots agent runtime.

**Comparison:** [December 7](https://github.com/romanfabiian234-oss/VM-Math/blob/548f48e1fc2268e096fc0050fe3ccb3873d03db1/reports/work-timeline.md) shows several fast renewals between agent turns; its Activity timestamps are not the same marker as process starts. [December 8](https://github.com/romanfabiian234-oss/VM-Math/blob/b82be01c437fcb6b84988214fe49689a056aab0c/reports/2026-12-08-vm-math-idle-cause-audit.md) shows millisecond worker-to-worker handoffs while the dispatch path was live, as well as longer gaps. Later ready-packet delays are not the same metric. [V416](https://github.com/romanfabiian234-oss/VM-Math/blob/e341540eb64ad20348458dd26b8b54d89b7a90e4/reports/v416/results.md) is a different unresolved disappearance; [V418](https://github.com/romanfabiian234-oss/VM-Math/blob/27d0c277b9ee6fc03bcc8ed072e61c08fa46c3b3/reports/v418/results.md) did not reproduce a universal 15-minute cap. Nothing here identifies an internal platform-session termination reason.

Next authorized iteration: observe an immediate supported dispatch (or permitted immediate continuation) for the same queue when a staged experiment exists and no coordinator is live. Record a real start or explicit deferral, not just successful publication. Monitor unimported inbox separately from persisted pending; use a schedule only for recovery, and never keep a process alive to evade a platform boundary.

[Sanitized measurements](ready-inbox-handoff-evidence.json)
