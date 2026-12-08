# Width promotion for the learned rational system

Compare fixed 16, fixed 24, full replay 16→24, and 16→24 restarting from completed minor-register writes of that very same equation. Do not reuse another input's answer or any external cache. Use frozen learned arithmetic/route weights throughout. Compare 96 sealed fresh systems per seed: row-scaled twins, primitive/coprime and singular controls, representable outputs blocked by oversized intermediate products, and truly unrepresentable outputs. Both row and column swaps appear. The independent exact solver is offline. We separately count canonical register write attempts, certificate hits, elapsed and reported CPU.

Require full 96/96 independent bounded traces **for each policy and both seeds**, with exact refusal stage/step, attempt trigger and no false success. Reuse must strictly reduce minor write attempts vs full replay without weakening the bounds. Claim a speed gain only if ≥5% measured in each of the two matched runs; report fixed24 timing separately.

## Result

**96/96 in both seeds for all four modes**. Fixed 16 answered 24; every width-24 mode answered 72. The 12 true final overflows and 12 beyond-width cancellable cases stayed refusals under this instruction contract. Prefix replay reused 161 writes, reducing minor operations **1157→996** compared with full replay. **It was slower**, not faster: full 14.83–14.87 s, serial prefix replay 22.98–23.19 s, fixed 24 about 13.27–13.35 s. Keep this negative timing result. Serialized lane restarts cost more than vectorizing the original three lanes; fewer operations alone are not a speed claim.
