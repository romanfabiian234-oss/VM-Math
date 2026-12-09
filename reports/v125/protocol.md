# V125–V127: locate and test known table-plan failures
Test frozen V124 predictions with complete operand coverage. If both seeds
leave at least 10 answer errors that can be repaired by changing only the
three physical choices while retaining predicted operators, bracket direction
and scale, create the V126 jobs from trusted recipes. V126 adds directional
conditioning, not more data; same fold 0, updates, train/held and seeds as V124.
If both full-answer scores improve by >=3 on fixed fold 0, admit a fresh
follow-up fit on fold 1. Otherwise run V127, an oracle error decomposition
with conditioning enabled, to decide if source admission or reasoning
remains the principal problem. Fold 2 is not queried. The oracle is analytical
and never represented as an inference-side ability.
