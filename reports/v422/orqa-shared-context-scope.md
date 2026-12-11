# V489–V493: Expert same-context optimization questions

Sources: [ORQA study](https://arxiv.org/abs/2412.17874) and [the author release](https://github.com/nl4opt/ORQA/tree/793beee5d9bd8083a1c5eb6fc567ed088801e5fe/dataset). This is distinct from prior synthetic controls. Do not use test items for fitting or distribute source case text/options.

## Admission and no-fit controls

The 1,468 test records represent **142** normalized contexts, all with multiple question types. Eight items contain normalized duplicate options: four only duplicate distractors, four make a correct option text identical to a distractor. V489 stopped at the integrity assertion; V490 retained the failure and quarantined the eight rows. All test reasoning fields are one literal placeholder. The 45 validation items contain real annotations, but 42 contexts overlap test verbatim and three more are flagged by a near-context check; do not use validation as an independent training split. Against the distinct pinned NL4Opt/OptiBench packages, no contexts exceeded the explicit near-match screen (not proof of novelty).

V491 kept **97 contexts with 1,015 questions** for no-fit controls. Longest option 297/1,015, first position 265, question alone 272, question plus true context 267, question plus shifted context 247, unrelated question in same context 230. None completely solved even one context group. True compared with shifted context: +2.16 points mean over contexts, descriptive grouped bootstrap interval −1.23 to +5.52. True versus another question under the same context: +3.67 points, interval +1.98 to +5.30. The length shortcut beat lexical matching; a lexical lift does not establish optimization understanding.

## Independent semantics before seeing keys

- **Procurement:** counting trips and weighting them by distance are both expressible, but not equivalent. An authored feasible instance needs two trips to the farther wholesaler if minimizing count, versus three trips to the closer one if minimizing distance. The published objective/parameter options follow distance, while the literal text asks to minimize trip count; keep both readings explicit.
- **Project selection:** the objective uses the value of selected projects. The sector caps aggregate their costs, not each cost independently. Authored test changes maximizers if cost is substituted for value; the checked options align with the intended roles.
- **Oven scheduling:** exact dynamic programming verified weighted tardiness against all 67,350 orders across 330 authored small problems. Absolute time difference produces disjoint optimum sequences for 110 families. A separate published precedence clause read literally points backward and rejects both valid non-idle schedules of the two-job witness; treat as wording ambiguity rather than inferred author intent. In the sampled 14 clear-to-check questions 13 options match the literal formal reading. Not a dataset-wide error estimate.

**Decision:** ORQA can support same-context, changed-goal diagnostics with independent annotations and whole-context scoring; no automatic admission of author answer keys as ground truth. For training, require genuinely separate case roots and a verifiable explanation or formal trace; this prepared source does not supply them in a disjoint split.
