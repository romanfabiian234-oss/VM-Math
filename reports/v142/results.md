# V142–V144: the order of a unit mention is not its semantic role
Four from-scratch fits, same 4,146-parameter capacity, 216 training examples,
260 updates. Both models read the same ordinary hashed word indicators;
the selected arm also used direction- and distance-aware features around a
format word. They were frozen before viewing metrics. On distinct authored
wording and contexts the held set has 108 counterfactual pairs (216 prompts).
Word-bag models: **0/108 fully correct pairs** for either seed. Local features:
**10/108 and 13/108**. The predetermined minimum +10 cleared, but total
accuracy did not improve: 108/216 and 106/216 vs 108/216 for both controls.
Distractor cases remain **3/36 and 4/36** and other contrast cases **7/72 and
9/72**. Do not promote this architecture or run further optimization on this
held panel. This is a controlled diagnostic, not an independent author and
not a result about full arithmetic answers.

Next distinguish mention role (requested/refused/described) from the surface
name of the unit. Use a shared per-mention probe and remove order/position
shortcuts by role swaps, then compare both exact pair coverage and overall
answers on new families. Do not repeat the failed wider local-context
approach.

Real activity: four processes completed, never more than two at once; first
launch after putting prepared proposal in queue **0.088 s**, train→eval
**0.012 s** and eval→diagnosis **0.066 s**, no scheduled wait inside the active
batch. From prior observed completion to new launch was **792.34 s** including
gap before wake, attach and actual planning. The Dots counter was absent.
No models changed in main. [Protocol](protocol.md) · [Actual queue](queue.jsonl)
· [Weights](../../checkpoints/v142-format).
