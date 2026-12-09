# V296–V303: exact goal-directed proof search and live replay of a learned search policy
All runs use [pinned author Metamath set.mm](https://github.com/metamath/set.mm/tree/d4351fbe07b75c3b9a2ea67ae61e8e86dff0215f) (CC0), with its exact blob and archive hashes verified in V293. Unlike reference-retrieval scores, successes below require the exact declared goal to be proven by individually replayed applications. Each two-action problem receives an already verified earlier fact boundary and earlier type witnesses derived from one author's proof. The search hides the two authored actions and all later state, but is **conditional on the supplied boundary** and uses earlier library assertions. It does not construct a full proof from scratch or prove that any two-step path is unique/shortest.
## Deterministic search
- **V296:** The fixed 14-rule registry qualified just five roots from a new sample; both shortest-first and goal overlap solved all five. Two held roots had verified alternative first actions. The code caps matcher invocations instead of applying a separate 12-output cap to the goal query, a deviation from the initial spec; no fit was admitted.
- **V297:** Top-24 lexical prior declarations rarely retrieved both authored actions. Exact calls on this audit were conditional on retrieving both known author choices, so its score is not autonomous proof success.
- **V298:** For a candidate final action, unify the entire goal and require visible facts for all except one inferred obligation. Search for that obligation and then recheck the final action. On 102 fit-scope and 109 held-scope roots after template dedup, this gave 12 and 5 exact two-action completions without conditioning on the author's rule IDs; direct alternatives are counted separately.
- **V299:** Revealing both correct rule IDs and the intermediate goal only as a diagnostic gave 218/237 with earlier types; exposing later source type witnesses added only two. This suggests rule or obligation selection has more headroom than merely adding type terms. It is **not** an autonomous score.
- **V300:** A structural gate checks ordered required literals, prefix/suffix anchors and support among currently visible facts before ranking historically allowed rules. With a matched 24-rule cap and exact verifier, on **125 fresh held roots** it yielded **50** two-action completions versus **8** under lexical selection. Both found one direct cheaper rule, counted separately. On 116 fit-scope roots the result was 54 versus 11. This is a fixed algorithm improvement on the stated benchmark, not learned reasoning or an independent source replication.
## Learned candidate-attempt allocation
V301 built a separately sampled, template-deduplicated panel of 236 fit and 222 held roots. Of these, 101/98 have both a verified success and a bounded unsuccessful candidate, meeting the preregistered volume gate. Maximum success from opening all selected candidates on the held panel is 100/222. A capped or unsuccessful attempt is not proof that the obligation is false. No proof bodies, raw candidates or private panel are stored in this repository.

V302 ran four 1,641-parameter scratch rankers (two matched starts and 160 updates per run). One/two-attempt results are a simulation from **prechecked exact outcome records**, not wall-time estimates:
| Policy | One attempt /222 | Two attempts /222 |
|---|---:|---:|
| Context overlap, strongest fixed baseline | 57 | 78 |
| Ordered, seed 83 | 62 | 87 |
| Ordered, seed 137 | 62 | 87 |
| Shuffle control, seed 83 | 65 | 83 |
| Shuffle control, seed 137 | 64 | 84 |

V303 froze all four exact checkpoint hashes, excluded known root IDs and coarse goal templates, and compared five policies on 202 fresh roots from the same library. Here the action searches **actually ran after ranking**, with at most two attempts per root. A proof counted only after both exact verifications:
| Policy | One attempt /202 | Up to two /202 | Actual attempts |
|---|---:|---:|---:|
| Context overlap | 46 | 57 | 358 |
| Ordered, seed 83 | 49 | 66 | 355 |
| Ordered, seed 137 | 50 | 64 | 354 |
| Shuffle control, seed 83 | 45 | 64 | 359 |
| Shuffle control, seed 137 | 47 | 64 | 357 |

The two-attempt benefit over context is real on these recorded roots, but the ordered model did not hit the one-attempt adoption threshold, shuffled models were similar, and some subject slices regressed at one attempt. **Do not adopt or claim an ordering breakthrough.** All four compressed experimental state dicts were verified losslessly; production weights and main are unchanged.
## Next frontier
Stop tuning this two-action panel. Increase proof horizon with a new causal fragment: independently validate a 3-action solution or a genuine branching goal with two missing obligations, ensure no shorter known route at the same checked budget, and distinguish better search policy from a larger candidate pool. Predeclare matched action-expansion counts, independently grouped new theorem roots and exact end state. Compare deterministic structural-first queue against a budget-aware introduction of proved facts; learned ranking is optional only after a new mechanism and held gate. Record impossibility versus search-cap abstention accurately.
