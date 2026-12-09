# V325–V331: exact arithmetic certificates on a new formal source

**Result:** verification worked on a narrow scope; this release did not qualify as an independently varied training benchmark. No model fit, weights, or defaults changed.

Source: [SMT-LIB release 2025 (non-incremental)](https://zenodo.org/records/16740866), v2025.08.04. The curator release specifies file-level contributor and license metadata. Only attributed compatible material was considered for these aggregate audits; no raw archive, source formulas, or per-root data were published. No external solver or source script ran. The full compressed byte identity was checked against the release MD5s (QF_RDL also retained its internal SHA-256).

| Audit | Verified | Limitation |
| --- | --- | --- |
| V325 exact difference bounds | Two organizer check files: one SAT witness and one UNSAT cycle, 2/2 source agreement | Excludes unknown-source SAL, nonconjunctions, and out-of-budget parses. No non-check root qualified. |
| V326 generic Boolean guard scope | Zero candidates | Sixty parseable scheduling roots exceed the generic branch budget. |
| V327 specialized scheduling | 0, 1, 3 rounds verified 1, 3, 4 UNSAT roots of 60, respectively; 4,058 certified individual branch exclusions in three rounds | 56 unresolved, no SAT root verified, no mismatches; one coarse shape in one source family. Individual exclusions are not 4,058 independent theorems. |
| V328 bounded affine conjunction | Five QF_LRA examples (four SAT, one UNSAT with three or more premises); zero of 569 sampled LRA files | QF scan saw three families before its declared-byte cap; all five came from one family. |
| V329 and V330 closed quantifiers | Initial parser found no roots; safe alpha renaming added 21/23 TPTP roots, 21/21 matching reference | All 21 single-clause; 20 outer negated existentials and one outer negated universal. No arbitrary nested quantification. |
| V331 independent archive families | Zero exact roots in 427 files sampled from twelve previously unsampled families after scanning the complete archive envelope | Main exclusions: depth, unsupported commands/declarations and provenance; this was capped scope, not a census of solvability. |

Every accepted UNSAT result is supported by an exact rational negative cycle or nonnegative linear combination (and, for the supported quantified cases, the checked closed quantifier transformation). SAT assignments are checked independently on the original parsed atom structure. For binary scheduling, each forced arm's proof uses only already justified constraints from the preceding round; unresolved roots are neither successes nor mismatches.

Archive SHA-256:
- QF_RDL: `c7270e875959b56a40959153e77e12e45c1c01abd9b282ff1d381f1dadb6c1b3`.
- LRA: `89f73c32150ccc1fdbda3dcb459e4c687a75bea2a96cb53a6d5f7f9c55c67bae`.
- QF_LRA: `91a1c814932f18327fd385ccac175ca85fce847c690fdcb4ba02c344096710c6`.

## Next experimental gate

Don't retune this single scheduling family or learn official SAT labels. Seek independent HOL-derived human-authored mathematical claims with strictly matched proof obligations and exact replay. First establish exactly which declarations can be parsed without invoking source code. If arithmetic is not independently checkable in sufficient cross-file volume, preserve that negative result and seek a separate observable proof format rather than fitting to syntax.
