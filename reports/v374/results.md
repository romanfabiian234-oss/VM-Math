# V374–V375: verified witness review and first automatic recovery

The saved 00:30 UTC recovery woke at 00:30:56.561758 UTC without any further user message. A fresh inspection at 00:31:15.511613 found no coordinator/job lease and only the two completed prior jobs plus one intentionally skipped branch. No completed work was replayed. A new reviewed packet used that same queue and one worker.

| Delay | Observed time |
|---|---:|
| Prior queue drained, 00:22:43.367578, to recovery wake | 493.194 s |
| Wake to new first dispatch at 00:31:41.585322 | 45.024 s |
| Last prior job finished to first new dispatch (empty-queue interval) | 538.218 s |
| Reviewed packet published to dispatch | 0.106 s |
| V374 finish to result-selected V375 start | 0.002893 s |
| Both new jobs from first launch to last completion | 0.706 s |

The empty interval reflects no prepared packet across the turns and then review/attachment during the wake, not measured resource exhaustion. No CPU activity is inferred from a schedule icon. There is a genuine difference between the millisecond handoff with admitted work and the minutes between admissible tasks. Current queue again drained with four complete, one intentionally skipped, no running or pending jobs. No Mac, Work/Codex, or paid compute.

## Validation findings

Reviewed the 24 frozen source candidates against the underlying [DROP](https://registry.opendata.aws/allenai-drop/) passages. This is an internal source-grounding audit (not externally annotated test data). Arithmetic was checked independently via exact rationals after selecting the relevant entity, time scope, and unit. For the count family, all relevant events explicitly enumerated in the allowed context were checked against the stated strict/inclusive threshold.

| Family | Directly supported | Ambiguous/approximate | Different operation | Published answer inconsistent |
|---|---:|---:|---:|---:|
| Difference of measured quantities | 6 | 3 | 1 | 2 |
| Count of qualifying events or groups | 8 | 2 | 1 | 1 |

Neither family reached the pending minimum of ten candidates. The queue selected scope diagnosis rather than training. Examples of error categories: confusing amount over a threshold with a number of qualifying events; missing a potentially qualifying event's measurement; treating a relative percent question as percentage points; subtracting two coincidentally matching literals where the operation is summing first. Review manifests, raw statements and evidence are not published. Next: predefine comparable units, operator type, and completeness of event enumeration, then screen a disjoint source slice before another fit.
