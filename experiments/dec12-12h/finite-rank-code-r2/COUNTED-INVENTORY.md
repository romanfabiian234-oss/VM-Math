# Counted inventory: a bounded correction, not a natural-language win

The main negative result is as important as the finite positive one.
A learned final head contradicted its own **correct** event directions on
415 of 31,104 anonymous sentence structures. The exact coefficient rule
repaired all 415 using those same directions. A second model with a
structured loss also solved the finite language. A deterministic grammar
solves it too, with **no model at all**. None of these paths is installed as
the default. On the available 409 token-reconstructed developer stories the
strict grammar accepted zero, including zero of 39 masked complement cases.
This is a refusal boundary, not a claim of better school-math performance.

## Reproduce

Use Python 3.12 with NumPy and CPU PyTorch 2.8. No data files, training
archives, credentials or online calls are needed. Keep assertions enabled.
All three files should be in one directory.

```sh
python -B d12xar_inventory_replay.py
python -B d12xar_inventory_replay.py --prompt 'Mara started the day with 12 cards. At noon Mara gave Jon 8 cards. In the afternoon Jon sent 7 cards to Mara. How many cards did Mara have at the end of the day?'
```

The first command refits 12 tiny models on the original, de-duplicated
384 anonymous training frames and exhausts the grammar. The second refits
only the direct model family for sign projection. The example returns
coefficients [1, -1, 1] and answer 11. To reuse the loaded predictors in
one Python process:

```python
import d12xar_inventory_replay as replay
replay.setup()
bundle, _ = replay.fit('direct')
answer = replay.predict('Mara started the day with 11 cards. At noon Mara gave away 8 cards. In the afternoon Mara gave Jon 3 cards. How many cards did Mara have at the end of the day?', bundle)
assert answer == {'coefficients': (1, -1, -1), 'answer': 0}
```

The grammar alone is `d12xar_inventory_v2.solve(text)` (standard library).
None means outside the supported language or count conditions; it does not
mean that every broader reading is impossible.

## Scope and disclosure

Exactly one tracked account, a single count noun, one opening, one noon
movement, one afternoon movement and one closing; exactly one role is asked
about in the fourth clause. The other three facts can appear in any order.
The two movements can name a single other party. Its opening stock is
unspecified. Identifiers are opaque ASCII alphabetic slot names, not
resolved natural entities. The declared inventory, not the other party's,
must be nonnegative after each step. All visible amounts are distinct
positive plain integers of at most six digits. An inferred balance can be
zero; an inferred transfer cannot. Extra events, missing roles, mismatched
units and actors, impossible intermediate stock and unsupported wording
are refused, not coerced. The grammar source gives the complete accepted
clause productions. A parser regression for "gave away" is included:
reserved predicates cannot silently become a second actor name.

The recognizer implements strong supervision **by design**. It supplies
clause segmentation, the question location, anonymous account vs other
identity and a single-unit contract. It already knows the full semantic
reading as an explicit baseline. The two learned decoders receive only
four token tuples with account/other/unit/number anonymized, not roles,
amounts or signed labels. The count safety guard subsequently uses temporal
roles, predicted orientations and visible amounts. It refuses impossible
results rather than replacing a model prediction with the grammar answer.
Verbal cues and source/destination groupings are authored priors. This
is not end-to-end induction from unrestricted English.

## Exact argument and test

Write opening + signed noon + signed afternoon − closing = 0. If event
directions d are ±1 and the question is the last field, then the label
for observed field i is **−d[i] × d[3]**. The structured decoder with
independent event logits h sums both orientations of each coefficient
pattern. Its probability is proportional to

```
cosh((s[0] h[0] + s[1] h[1] + s[2] h[2] − h[3]) / 2).
```

By the triangle inequality and monotonicity in the absolute argument,
nonzero logits have a unique winning coefficient pattern given by the
sign product. This is a claim about one structured head, **not** an
equivalence theorem for a learned unconstrained final classifier. A mean
of heads needs checking separately; on this domain the three structured
replicas and the three direct orientation replicas agree on every local
sign. The single-item projected API refuses exact direction ties.
Absolute orientation loss includes the question; merely reversing all
directions is not credited. All eight output patterns are retained,
including the invalid all-negative one.

After anonymization each of opening/closing has 3 phrasings; each
movement has 6 phrasings with 2 directions. Each sentence role can
be a declaration or a question, giving 2 × (3+3+12+12) = 60 distinct
local token tuples. Exhausting 3 × 3 × 12 × 12 × 24 = 31,104 frames
includes every allowed local choice and every assignment of statement
order and question. A positive witness uses opening 41 and transfers 11
and 5. Different well-formed magnitudes do not change the anonymous
tensors; numerical guards are still required. The 31,104 views are
neither independent data nor individually novel. The benchmark includes
training frames. The replay checks all coefficient maps and reconstructed
answers, with a strided subset additionally through the single-text API.

## What did not pass

The predeclared development gate required a 24-case improvement over
the direct decoder on 384 exposed wording views (192 after anonymization).
Structured 384 vs direct 380 **failed**. Direct orientation projection,
an explanatory follow-up, reached 384 as well. No external holdout was
opened or hyperparameter selected. On the exhaustive product the rule
and structured head both reached 31,104; the learned direct head 30,689;
anonymous bag 10,584; ungrouped lexical 17,424. See the JSON record for
state-parity checks and the separate, unsuccessful broader role-reader
context. Those earlier natural results are aggregate provenance, not
recomputed by this synthetic-only script. A positive finite regression
repair must not be read as a passage through the broader gate.

The standalone CPU refit on Python 3.12.16, PyTorch 2.8.0+cpu and
NumPy 2.5.5 reproduced all 12 original state digests, 12 training-curve
digests, 12 vocabulary digests and the four finite score pairs. Digests
are evidence for this environment, not guaranteed across different builds.

