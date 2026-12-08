# Does a learned local cue mask reduce subword distractor errors?

Previous true n-grams helped held inflections but regressed some distractor examples and did not pass the lexical gate. Here both arms receive the same character channel, relative token representation, architecture, exact synthetic cue-position targets, weights at seed and update budget. The control trains the cue head as an auxiliary but never uses it to weight character features. The candidate gates that character channel with the learned local context before semantic attention. The cue head sees word and relative positions, not scoring labels or the computed answer at inference.

Freeze 256 new systems: known forms, unseen morphological forms, familiar cues with morphological distractors in a different clause, and unseen roots. Both seeds: require at least ten percentage points gain on morphology or distractor examples consistently, ≥85% in the gaining stratum, no >2 familiar losses and no new false accepts. This is not unrestricted text understanding; no author sources are used in training or selection.

## Result: no robust incremental gate gain

Both seeds kept known **64/64**. Free → context-gated: morphology **60→55** and **64→64**, distractors **63→64** and **57→64**, unseen roots **0→1** and **0→0**, out of 64. The +7 distractor gain in one seed did not repeat at that magnitude, and morphology worsened in the other. One model still accepted eight invalid unseen-root samples under either arm. Do not claim that masking alone solves the lexical problem. Preserve both arms and exact optimizer state.
