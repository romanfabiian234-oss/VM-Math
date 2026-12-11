# V680: Certified synthetic proof support did not yield a robust ranker

V678–V679 could not train on FOLIO v0.0. V680 did not reuse validation as training. It generated 900 new original Horn contexts with executable ground truth, trained two class-balanced logistic rankers (lexical features, and the same features plus sentence-graph propagation), and evaluated 220 original test contexts using distinct tokens and rendering templates. Four structural patterns were shared, so this tests wording/token shift, not unseen logical depth. A truth-table oracle independently verified 626 deletion labels, agreeing with forward closure. The formal FOLIO split, previously analyzed in V676–677, is evaluation only.

| Proof preserved at oracle-provided support size | Positional prefix | Word overlap | Learned lexical | Learned graph |
|---|---:|---:|---:|---:|
| Generated held wording (220) | 5 | 0 | 1 | 0 |
| FOLIO formal validation slice (68 across 34 story roots) | 30 | 33 | 38 | 43 |

The graph's FOLIO ranking increase is descriptive and conditional on a sufficient support size supplied by an exact oracle. The external choice was limited to formula-matching monadic rows, not all FOLIO and not an untouched selection. The graph threshold detected only 21 of 305 essential deletions in this same external slice, and called 6 of 71 nonessential deletions essential. Its generated held-wording proof score was zero. These failures rule out promoting it as an automatic evaluator or method for selecting context without supervision. No independent improvement in math reasoning is established.

The external validation source is [Yale-LILY FOLIO v0.0](https://github.com/Yale-LILY/FOLIO); only aggregates and original experiment code are included. A sharper next comparison is a deterministic role-grounded antecedent/head/witness plan against the non-directional graph, with refusal when a paraphrase cannot be parsed.
