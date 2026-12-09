# Optuna in the existing VM-Math queue: V137–V141
Optuna 4.6.0 TPE and plain random order, both 12 trials × 115 updates, same
parameter space, table groups and four initial configurations. One process
per active study, no separate scheduler. Optuna is optional. It is useful
for proposing parameters, not for discovering research goals. The queue
automatically admitted a second wave from saved results then held evaluation.
The planned held test had **376 direct / zero percent labels** and failed
the preregistered mixed-class gate; no score was reported for that test.

| Measurement | Plain random | Optuna TPE |
|---|---:|---:|
| Internal selection balanced accuracy | 96.98% | 96.98% |
| Secondary TAT-QA DEV balanced accuracy | 95.98% | 95.98% |
| CPU time, same 12 trials | 3.93 s | 4.83 s |
| Sum of process wall measurements incl. optional imports | 4.13 s | 5.11 s |
| Peak observed job RSS | 283 MiB | 322 MiB |

Both picked **byte-identical weights**. DEV was excluded from fit and search
for this run but was seen in previous project experiments. The 23% CPU
overhead and absent gain do not justify using TPE by default for this problem.
No comparative Dots quota number: the service did not return a Dots balance.
No proof these timings transfer to larger trials or improve final math answers.
On a distinct synthetic paired stress set the selected model got both requested
formats right on **7/48** pairs. The useful next experiment is a separate
representation stage conditioned on explicitly requested format, not a larger
search over the same model.

**Autonomy & recovery.** First wave → second **0.0102 s**, second wave →
strict held gate **0.0103 s**, fallback diagnostic → paired stress **0.0133 s**,
real launches within running coordinators without additional user messages.
For comparison, the earlier non-Optuna scale series had **0.0100/0.0133 s**
handoffs. TPE did not improve dispatch latency. The unsupported mixed held
panel caused **24.79 s** to authorize a secondary analysis; bad data are not
interpreted as a bad model. Before the initial launch there was a **731.91 s**
inter-session/drafting gap. These are observed intervals, not proof of
uninterrupted work. Both passes reopened the six existing completed trials.
In a separate validation copy, a real kill during training resumed at update
**23** and finished six distinct trial slots. No killing valuable runs.
One writer per SQLite study; public checkpoint is gzip-compressed.

[Optuna recovery documentation](https://optuna.readthedocs.io/en/stable/faq.html) ·
[Protocol](protocol.md) · [Study log](study-queue.jsonl) ·
[Interruption receipt](recovery.json) · [Study and weights](../../checkpoints/v137-search).
