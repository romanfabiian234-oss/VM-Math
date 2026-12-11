# V524–V526: Full single-mode scope audit and safe evaluation index

Expanded the [j30 issue](rcpsp-rendered-precedence-audit.md) to **all 400 single-mode RCPSP descriptions** in the [pinned SCHEDBench release](https://huggingface.co/datasets/SCHEDBench/SCHEDBench/tree/ef7824987893b1197affdc53a91bc6866ff3c1d8), matching each against the [official PSPLIB archive for its size tier](https://www.om-db.wi.tum.de/psplib/getdata.php?mode=sm). Show exact typed duration/demand/capacity alignment and a precedence subgraph, without equating a generated description with human-authored transfer.

| Real activities | Full edge agreement | Missing at least one edge | Cases with material missing precedence | Objective changes proved without any answer key |
|---|---:|---:|---:|---:|
| 30 | 45 | 55 | 53 | 7 |
| 60 | 25 | 75 | 75 | 10 |
| 90 | 16 | 84 | 81 | 11 |
| 120 | 7 | 93 | 93 | 1 |
| **Total** | **93** | **307** | **302** | **29** |

**1,095** missing precedence edges were observed; **1,057** are not implied by other rendered edges or fixed milestones. For V525, “objective changes proved” means a time/resource-verified schedule for the rendered graph finishes strictly below a **necessary** lower bound on the original problem (critical path or cumulative resource energy). Published “best known” answers never enter that calculation. Example: j6010_10 has original lower bound 73 and a verified rendered schedule of length 62; j12010_1 has original lower bound 111 and verified rendered upper bound 107. Non-witness cases are unresolved, not proved equivalent.

[V526 machine index](rcpsp-single-mode-admission-index.json) includes only original public identifiers and audit flags. All **307** changed graphs quarantined from canonical-key evaluation and model training. The **93** complete graphs were split into **72** diagnostic and **21** confirmation-only evaluation roots by canonical source parameter group, with no group overlap. Source objectives and prose are not included. Generated surface language, skewed retention (7/100 at size 120), and unresolved benchmark answer stability limit any claims of model quality.
