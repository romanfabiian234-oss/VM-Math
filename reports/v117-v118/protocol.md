# Before compute: investigation and admission rule
V116's frozen K16 exposed 52 more reachable evidence pairs than K8 on the old
V115 panel, but its ranking improved by only 13. Compare **retraining** K8 and
K16 at equal architecture (145 parameters), 220 updates, seed pair (37, 83),
and annotation sources. K16 may see additional train rows where both annotated
sentences become reachable; this is not a ranking-only intervention.
On the reused V115 development panel require +5 exact gold pairs for each seed
to admit frozen replication. Otherwise admit an oracle-versus-ranking diagnostic
and stop scaling the failed direction. Neither job is initially in the queue.
Second-stage pages were downloaded and hashed before the fit; no second-stage
questions, metrics, or gold labels were examined when setting the gate.
This measures natural nonnumeric evidence retrieval only, not math accuracy.
