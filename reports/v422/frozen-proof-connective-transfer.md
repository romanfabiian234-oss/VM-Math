# V675: Frozen connective-direction transfer did not justify promotion

This is a pre-grounded task: each statement has already been mapped to P or Q by hand. The component must then identify P→Q, Q→P, equivalence, or abstain for tasks outside the supported output types (such as explicitly requesting the converse). It does not extract predicates, check validity, or return proofs.

The 90 original training strings were three variants each of 30 short constructions. A single actual ridge fit used 1–3 word n-grams on Dot Cloud. The linear model, conservative symbolic connective rules, and forward-direction default were fixed before writing the held-out panel. Fourteen original contrastive prompts and ten independently worded, source-grounded paraphrases were manually assigned to classes. This is a small diagnostic, not a blind benchmark; roots are not a random sample.

| Panel | Ridge | Conservative rules | Forward default |
|---|---:|---:|---:|
| Original wording contrasts | 3/14 | 2/14 | 5/14 |
| Source-grounded paraphrases | 5/10 | 4/10 | 3/10 |

Across all 24, the ridge fit tied the simplest baseline at 8/24 and reversed a one-way implication eight times. Conservative rules had zero reversals, but only six correct total, with substantial abstention. There is no support for deploying either on arbitrary proof prompts. Actual premise/consequence extraction remains untested.

Source context: [Hammack, Book of Proof](https://math.colorado.edu/~stade/Discrete2024/BookOfProof.pdf#page=57), [Stony Brook, propositional logic](https://www3.cs.stonybrook.edu/~pramod.ganapathi/doc/discrete-mathematics/propositionallogic.html), [UCSD CSE20, equivalent conditional forms](https://cseweb.ucsd.edu/groups/Gill-rawfiles/SolWeb_CSE20/u1notes.html), and [DePaul discrete mathematics review](https://condor.depaul.edu/sepp/MAT140/140ReviewFinalW04.htm).
