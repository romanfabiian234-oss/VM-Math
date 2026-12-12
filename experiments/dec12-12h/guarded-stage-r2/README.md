# The requested register changes the equivalence relation

This opt-in diagnostic is for an **explicitly supplied** ordered integer plan. It does not parse prose or infer which quantity represents inventory. It is neither a change to the default final-value solver nor a validation of a language model. An equality of partial functions uses the returned arithmetic value (or undefined), not the specific failure diagnosis.

## Example and scope

```python
from d12xar_stage_obligation import evaluate, compare

p = (0, 1, 2, 1, 0)  # (a - b) + c
q = (0, 2, 1, 0, 1)  # (a + c) - b
x = (2, 5, 6)
assert evaluate(p, x, goal="final", profile="balance").value == 3
assert evaluate(q, x, goal="final", profile="balance").value == 3
assert evaluate(p, x, goal="final", profile="stock").status == "first_guard"
assert evaluate(q, x, goal="trace", profile="stock").value == (8, 3)
assert compare(p, q, goal="final", profile="signed") == ("equal", None)
```

Supply three slots in a common, caller-defined coordinate convention. No unit conversion, rounding, guessed replacement operand, branch selection, input alias inference or assumed event order. Paths are literal `(i,j,k,u,v)`: three distinct zero-based slots, first operator u = 0/1/2/3 for +, −, ×, exact division, then v with the same codes applied to the intermediate and slot k, or v = 4/5 for reverse subtraction or division. Division by zero or a non-integral intermediate fails. A requested `first` reads the first two slots only. A later arithmetic failure cannot undo a successful prefix. `trace` is an atomic two-register result, not a partial stream.

- `signed`: independent integer inputs, intermediate and output.
- `balance`: nonnegative inputs and final scalar. A first register may be negative.
- `stock`: balance plus nonnegative first register. Equality at zero allowed.
- `reserve`: balance plus strictly positive first register. Equality at zero rejected.

`evaluate` reports status and a value only on success. An absent plan or required input returns `missing_plan` or `missing_input`. Optional exact integer `observed_first` and literal `required_path` pins can reject an otherwise valid execution. Exact order is checked only in the listed five-field syntax. A missing observation is not simulated. Use these checks if order or an intermediate has actually been supplied. Do not replace the supplied plan merely because final arithmetic agrees. Missing optional information is not an instruction to guess it.

## Classification

The 144 paths give 10,296 unordered path pairs. All 123,552 pair × goal × profile comparisons were decided. Each equal block has a sufficient algebraic key. Distinct blocks are separated by explicit integer worlds, not a search-based assumption of inequality or equality. `compare` returns equal, different with a world, or unresolved (including a missing plan). The table concerns complete integer worlds, no extra observation/order pins and only the declared arithmetic map.

| Goal | signed | balance | stock | reserve |
|---|---:|---:|---:|---:|
| First scalar | 18 | 18 | 18 | 18 |
| Final scalar | 80 | 80 | 92 | 105 |
| Complete trace | 108 | 108 | 108 | 108 |

**Why the equalities hold.** Use the [signed exact rewrite key](../ordered-probes-r2/) for the final map. A final-only input/output gate preserves signed equivalences. A prefix key commutes only the arguments of addition and multiplication, and thus preserves exact first-register value and definedness. The pair of prefix and final keys suffices for a complete trace, including either intermediate condition. For stock, the only potentially negative first register on nonnegative inputs is subtraction. In `(a−b)−c`, final ≥ 0 already implies a−b ≥ 0. All remaining potentially binding differences retain the ordered prefix. For reserve, retain the prefix except that `(a/b)/c` and `(a/c)/b` share the signed-exact domain bc ≠ 0, bc divides a; on nonnegative inputs there, both first registers are strictly positive exactly when a > 0. This does not justify merging `a/(bc)` when a = 0.

Of 132 distinct path pairs equivalent under the signed final key, 42 split under the stock final map, 93 under reserve and 96 when the complete signed trace is requested. Some failures can have different reason codes yet still be equivalent as undefined arithmetic results. Distinct first registers can represent different quantities even if their observed numeric values coincide.

An independent source-reviewed evaluator checked 1,651,968 oracle evaluation cells across 956 worlds and replayed every classification. It covered 1,728 missing-suffix controls, 960 observed-register checks and 144 literal-order pins. This is implementation assurance under explicitly supplied contracts, not independent language validation.

## Historical trace diagnostic

Only the 356 direct two-action, three-distinct-input marked TRAIN traces inside the earlier depth study were used. Their original intermediate and final values were nonnegative. Of these, 266 admit another signed alias. At the recorded numbers, at least one such alias changes the first value in 139 cases and violates a **hypothetical** stock condition in 24. Choosing the first equivalent catalog path after compressing selected slots in ascending order changes the intermediate in 56 and makes it negative in 2, preserving the signed final result. This illustrates a rewrite hazard if a caller explicitly requests the register or supplied a balance constraint, not an estimate that 24 real-world questions had stock guards or that a predictor made those errors. No forecasts, training or transferred data.

## Run portable checks

Alongside the two sibling packages [fixed-rank reachability](../fixed-rank-reachability-r2/) and [ordered probes](../ordered-probes-r2/), from this directory:

```sh
export PYTHONPATH=../fixed-rank-reachability-r2:../ordered-probes-r2
python -B -m unittest -v test_d12xar_stage_obligation.py
python -B d12xar_obligation_compare.py
```

These standard-library checks cover the supplied execution API and the classification, not a replay of the private TRAIN subset. The bundled aggregate includes the dependency hashes and original diagnostic counts.
