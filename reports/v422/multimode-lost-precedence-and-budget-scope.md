# V527–V534: The missing-successor fault also affects multimode scheduling

Sources: [SCHEDBench](https://huggingface.co/datasets/SCHEDBench/SCHEDBench/tree/ef7824987893b1197affdc53a91bc6866ff3c1d8), [the pinned author renderer](https://github.com/SCHEDBench/SCHEDBench_Datagen/tree/df2c2150e2cd071be21c46648249be79d3667bf3/src/domains/rcpsp/multimode), and [PSPLIB multimode canonical archives and proved optima](https://www.om-db.wi.tum.de/psplib/getdata.php?mode=mm). This is dataset validation, not a learned score.

V527–V529 reconciled all 300 renderings by exact labeled mode choices, durations, renewable capacities and nonrenewable budgets. Generic capacity lines were typed only when supported by explicit typed mode clauses; two zero-duration, zero-demand fixed milestones legitimately need no individually enumerated choice. The author asset's plain-mode wording combines resource descriptions, but the enclosing rules explicitly enforce the two distinct resource policies.

| Real activities | Matched roots | Complete graph | Missing edges | Roots with verified difference in feasible schedules | Objective differences proved |
|---|---:|---:|---:|---:|---:|
| 10 | 100 | 60 | 66 | 33 | 3 |
| 20 | 100 | 28 | 201 | 71 | 5 |
| 30 | 100 | 20 | 271 | 79 | 10 |
| **Total** | **300** | **108** | **538** | **183** | **18** |

In V530, 488 material edges have constructive counterexamples with **both** the time-based renewable and total nonrenewable resource rules satisfied. Incorrectly treating the latter as merely per-period would admit invalid assignments on **271/300** roots. This is a counterfactual about scope, not a claim that the author instructed readers to ignore the explicit global bound.

For j10 and j20 (V531), checked schedules in 8 rendered graphs beat the independently published **original** optima. For j30 (V532), independently derived critical-path and cumulative-energy bounds incorporate global resource-budget feasibility by dynamic programming over mode assignments. Out of 18 post-screen cases, **10** valid rendered schedules beat a necessary lower bound for the original (e.g., j3019_6: 19 < 24), without using source answer keys. These are strict discrepancies, not claims of finding the optimum of the rendered graph.

V534 confirms the same defect as in single-mode: **one of ten multichild templates keeps only the first successor**. All 538 losses are consistent with that exact emitted-sentence signature and the canonical row order. V533 stopped safely on a transcription error in the expected checksum; V534 used the independently verified pinned file, without executing upstream code.

**Combined scope:** among 700 single- or multimode RCPSP renderings tested, 499 change the graph (307 single + 192 multi). Keep those roots out of canonical-key model evaluation and all of these audit data out of model training. No upstream dataset changes or contributor outreach were made.
