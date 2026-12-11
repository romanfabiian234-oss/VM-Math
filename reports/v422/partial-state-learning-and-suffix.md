# V501–V502: Learning partial time and accrued cost helps unevenly

Both controlled two-seed studies used the exact three-job recurrence. Two ordinary queue workers ran concurrently per study, with shared initialization and sampled minibatches between experimental arms. No user input was required. Generators produced 7,200 training comparisons and held different exact tuple roots; neither ORQA nor OptiBench questions/answers were included. Subsequent V502 reused the inspected V501 control panels and is exploratory.

| Exact authored panel | V501 score-only → partial-state auxiliary, seed 37 | Same, seed 83 |
|---|---:|---:|
| Held ordinary in-range | 2,417 → 2,461 /2,700 | 2,428 → 2,427 /2,700 |
| Wider numbers | 2,230 → 2,311 /2,700 | 2,241 → 2,262 /2,700 |
| Deliberately locally-cheaper reversal cases | 584 → 546 /840 | 633 → 627 /840 |

The auxiliary output head can learn approximate exact state. The comparison output head was not supervised, so its error is **not** evidence of missing latent information. Improvements on wider numbers do not compensate for the targeted in-range reversal regression.

V502 executed an exact suffix transition from *predicted* partial state. Additional exact cost-margin supervision improved the reversal-only scores of this route from 590→608 and 659→698/840 before rounding; held in-range overall scores were only 1,983 and 2,052/2,700 with this margin, worse than the original direct routes. Rounding did not reliably improve every slice. Exact supplied prefix state leads to all correct outputs by construction; that oracle does not demonstrate learned reasoning.

**Decision:** no adoption or scaling. Next design an unseen scope test in which hidden length and residual deadline—not incidental numeric magnitude—change the preferred candidate. Separate certainty of the learned prefix state from exact execution, and separate natural-language supervision from the mathematically verified generator.
