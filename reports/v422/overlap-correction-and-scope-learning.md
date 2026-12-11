# V479–V481: How much of the “external” benchmark was actually new?

**Correction to V476.** Different project names did not imply different prompts. In the pinned 605-record OptiBench release, **81** prompts exactly match normalized original NL4Opt TRAIN and **219** match TEST; masking numerical values raises TEST overlap to **229**. Four-token masked Jaccard ≥0.5 flags 85 against TRAIN and 231 against TEST, not additional proof of duplication without review. The source names should not be used to determine disjointness.

The 10-root/27-anchor V476 program therefore was **not an independent generalization test**: six roots match text exactly (two TRAIN, four TEST). Removing exact/masked-exact and Jaccard ≥0.5 roots across all original splits leaves four roots/12 anchors. Nearest cue: 12/12. Frozen models: 12, 11, 12 and 12/12. Nothing here establishes transfer, nor proves that remaining prompts are free from pretraining exposure. V476's unfiltered artifact is retained and prominently qualified. V472–475's arithmetic contradictions are independently verifiable, but different names likewise cannot establish independent language examples.

## V479 matched two-seed follow-up on scope

Same initialization, sampled minibatches and network in pairs; both used original NL4Opt training plus explicitly authored controls; auxiliary learned cue location, base polarity and whether the clause reverses it. Each of two parallel ordinary workers completed 1,500 paired updates, about 83.3–83.7 wall seconds in the existing dispatcher. No OptiBench or V477 prompt used for fit or selection.

| Measured split | Seed 37, same net plain → auxiliary | Seed 83 |
|---|---:|---:|
| Original NL4Opt held direction | 208 → 209 /220 | 210 → 209 /220 |
| Unseen authored form, direction | 265 → 304 /512 | 268 → 224 /512 |
| All four decisions correct in novel authored group | 0 → 24 /128 | 0 → 0 /128 |
| Base direction at supplied correct cue, authored test | 301 → 512 /512 | 505 → 512 /512 |
| Reversal at supplied correct cue, authored test | 264 → 291 /512 | 245 → 255 /512 |

**Decision:** reject scaling or deployment. Lexical polarity can be learned under these controls; actual reversal stays unreliable and overall effect reverses across seeds. Next evaluate on truly disjoint human sources with explicit clause roles and adjacent distractor/negation pairs; compare exact units and objective contracts separately. Do not count previously seen NL4Opt copies as independent evidence.
