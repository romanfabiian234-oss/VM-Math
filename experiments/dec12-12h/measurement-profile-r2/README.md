# Unit changes can invalidate an integer program without changing the measured answer

Experimental, opt-in arithmetic and a diagnostic of a **frozen** reader. No new training, deployment change or automatic intent classification. The testable claim is about signed exact-integer stage semantics, not generalization.

## Reproduce the arithmetic

Requires Python 3.10+ and the unchanged [typed ratio module](../typed-ratio-stages-r2/d12xsr_quantity_intent.py) at sibling location (SHA-256 dc9bb821e1ef5af6f034d086ae75098198a1cc8f24f59150a557f20cc3542be2). No additional dependencies.

```sh
export PYTHONPATH="../typed-ratio-stages-r2"
python3 -B -m unittest -v test_d12xar_measurement
python3 -B d12xar_measurement_crosscheck.py
python3 -B d12xsr_rational_unit_orbits.py --out fresh-orbits.json
```

Use a new output path. Compare counts, not timestamps. The first suite checks 20,250 integer refinements (2,970 rate-path losses; 1,527 inverse-rate gains; 720 both), seven type rejections, 512 small-domain checks and 1,944 input/output scaling cases. The third command independently enumerates primitive ratio coordinates. The second cross-checks the two executors from 15,625 displayed triples, including 6,050 coarsenings and 5,200 refinements with rational factors leaving integral coordinates.

The [orbit proof](ORBITS.md) applies to the five signed-exact partial functions whose rational expression is a*b/c. Their domain inclusion is strict: a=4, b=9, c=6 yields the integral answer 6 only by product first. Scaling measured b,c by the same positive integer k leaves the continuous quantity fixed. Only rate-first can lose exact definedness, and only inverse-rate can gain it. If one also changes output coordinates by m, the target scales by m. Exact admissibility becomes, in file order: c divides mab; kc divides ma; c divides b; b divides c AND c divides mab; ma divides kc AND c divides mab. The one-way rule need not apply under this two-axis change. Do not cancel a genuine prerequisite such as making a whole item first.

## Descriptive model audit, not an independent test

The audit used exposed GSM8K TRAIN cross-fitted forecasts. It is **not reproduced by the arithmetic commands**; only source-free aggregates and receipt hashes are provided. The sample is conditional, not a population estimate. Screen: 60 three-slot proportional cases, excluding 22 linked to earlier recorded reviews. Before reading the remaining text, expand if at least eight remain and either two domain-only errors or six hypothetical teacher execution losses occur; observed 38, three and fifteen respectively. The latter was a risk screen, not evidence of a suitable physical unit change. Both readers independently sealed judgments on all 38 before target reconciliation. They agreed on 30 intent labels, all 38 unit eligibility flags, and with the source on 36 rational maps. Two unresolved cases (including a role transcription disagreement) were not silently amended.

Original strict keys: 23 matches, three equal rational maps with different integer domains, twelve different maps. In the 15 cases jointly licensed as continuous with matching source maps, counts were five, three and seven. The three are not awarded extra credit on the original metric. An integral numerical result alone never establishes a continuous interpretation.

For all seven also judged to have a common scalable measured input unit, a purely mathematical factor 1,000 invalidated two teacher paths and one previously selected path. This calculation did not touch text or re-rank the model. Separately, real paired text changes used hours→minutes, kg→grams (twice), ml→microliters, miles→yards, meters→decimeters and dollars→cents. All seven passed both raw ingests, expected slot transport and expected masked-word changes. The same frozen fold state was used before and after; no target orientation reached the predictor. Two teacher paths and one previous model-selected path were undefined after these named conversions too.

| Diagnostic | Original | Named conversion |
| --- | ---: | ---: |
| Full signed partial-function agreement | 2/7 | 1/7 |
| Rational map agreement under the specified continuous interpretation | 4/7 | 3/7 |
| Same numerical answer | 4/7 | 3/7 |
| Unguarded top plan has the target rational map | 3/7 | 2/7 |

One correct map lost, no new one gained. In that pair the top unfiltered plan still had the correct rational map, but both divide-then-multiply orientations became illegal. The decoder chose a different operation. Changing just values with old scores gave 3/7; changing just words with old magnitudes gave 4/7. These last two interventions are **nonphysical controls**, not coherent changes of units. Dropping legality wholesale is unsupported: on the converted views it recovered one correct map but would discard two others the filter had saved. The tiny reviewed subset licenses neither a router nor a general score adjustment.

