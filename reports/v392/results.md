# V392–V393: scratch selector under a fixed endpoint-choice language shift
Pinned NLGraph graph source and isomorphism method: [V390](../v390/results.md). Reusing the inspected official test split as a development diagnostic, not a sealed benchmark. 316 train and 64 development graphs provided distinct shortest-path costs for two endpoints; Floyd–Warshall and Dijkstra independently agreed. Route choice is a two-option language problem with graph endpoint/cost binding supplied; the GRU is not given edges and does not learn shortest paths.

One CPU thread; two locally initialized 32-unit GRUs, 100 AdamW steps, seeds 37 and 83. Four authored command forms for training, with two option swaps each: eight unique inputs. Freeze four additional authored wording forms before fitting. Swapped pairs have identical word multisets and change the correct option and cost; two held forms place the chosen option first and two place it last. There are only four independent language-form families: repeated graphs vary arithmetic outputs but not surface commands. The inflated pair denominators are descriptive, not independent language observations.

| Held pairs passed per surface family (out of 64) | Form 0 | Form 1 | Form 2 | Form 3 | Total |
|---|---:|---:|---:|---:|---:|
| Seed 37 | 64 | 0 | 64 | 0 | 128/256 |
| Seed 83 | 64 | 64 | 64 | 0 | 192/256 |
| Always pick first mentioned | 0 | 64 | 0 | 64 | 128/256 |
| Always pick last mentioned | 64 | 0 | 64 | 0 | 128/256 |
| Constant choice / bag of words on balanced pairs | 0 | 0 | 0 | 0 | 0/256 |

Both seeds passed all eight training commands; held gain over the positional control occurred only in one seed on one form, and the fourth form failed in both. No generalization or deployment claim. Stop extending a handful of authored language templates; a larger parameter count cannot make this a valid natural-language evaluation.

Independent wake 03:00:58.330012 UTC, first launch 2026-12-11T03:01:48.061Z, observed empty-queue interval 1738.691 s, measured peak RSS 285 MiB. Completion to next launch 5.379 ms; final completion 2026-12-11T03:01:52.274Z. One queue, one worker; 20 complete, one earlier failure, five skipped; none running or pending.
