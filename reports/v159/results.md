# V159–V161: word order helped identify current facts, but transfer is uneven

Four scratch GRUs, 2,946 parameters per model, 250 updates, 648 clauses
per fit. Candidate clause spans, numbers and threshold were supplied. The
sorted control was intentionally invariant to word order; it is not a
competitive pretrained baseline. Arithmetic is performed by a fixed
comparison rule, not by the network.

| Arm | Both clause statuses correct / 288 | Correct final branch / 288 | All four cases correct / 72 |
| --- | ---: | ---: | ---: |
| Sorted words, both seeds | 72 | 144 | 0 |
| Original order, seed 37 | 106 | 168 | 12 |
| Original order, seed 83 | 140 | 192 | 24 |

Both ordered runs met the prespecified minimum improvement of 12 complete
groups. The type of transfer differed between seeds: reordered known
wording 60/96 vs 20/96; correction and quote 12/48 vs 48/48 each. Unseen
status words: all arms 12/48, with zero complete groups. The fit-only
vocabulary cannot distinguish the two unseen labels. Ordered models
still wrongly abstained on 116 and 88 of 144 cases with a current value.
Neither invented a unique current value for the conflict/missing cases.
No change to defaults. No external benchmark or raw operand extraction claim.

Ready-to-start 0.069 s; fit-to-evaluation 0.013 s; evaluation-to-diagnosis
0.014 s, in a single queue run. Peak per-job RSS 281 MiB; maximum two
heavy jobs. Prior compute-free interval was 839.46 s, including waiting
before this user-directed resumption, not uninterrupted computation.

Next: compare structured token-level supervision for the endorsed vs
archived assertion against unstructured training on the same architecture;
hold out compositional changes and use character-level/lexical anchors
only when an informative cue is actually available. No identical rerun.
