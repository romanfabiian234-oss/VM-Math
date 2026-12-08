# Independent value problems and anchor-order consistency

12 freshly AI-authored prompts from an independent reviewer who did not receive the training templates; answer key prepared separately and validated with exact cents. Eight solvable, two missing a necessary relation, one below the minimum possible receipts and one whose rational solution gives fractional item counts. Both frozen tag/pointer checkpoints, supplied exact entity anchor strings, no human clause rewriting or semantically normalized phrases. Compare single view against requiring identical source spans after swapping entity order (count/receipts stay put; price addresses swap). Both tracks refuse negative or non-integer item counts, and both separate wrong answers from abstentions. No fitting or threshold calibration using this panel. Same-answer coincidence does not count as a consistency proof, and an abstaining system is not called accurate on positives.

## Result

All 12 items were lexically eligible in both seeds. Both tag/pointer checkpoints refused all eight solvable cases as well as all four invalid cases, with and without entity-swap agreement. **0/8 positive solutions** is the relevant result, not 4/4 invalid refusals as stand-alone accuracy. No hallucinated answer passed here, but abstention alone does not establish a useful correctness rate. The cases were not used to train the frozen checkpoints.
