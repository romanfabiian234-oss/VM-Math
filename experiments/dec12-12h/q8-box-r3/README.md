# Q8 | Exact robustness of a discrete decision in a closed score box

**Post hoc diagnosis, not a speedup.** Reuses all 1,152 synthetic [MA3](../matching-r3/README.md) inputs unchanged. A cheaper score representation sometimes changes the winning source graph. Certifying the box can avoid retrieving full scores in 725 cases, but the certificate costs more CPU than using resident original scores. There is no change to the model or default decoder.

## Contract

The [exact additive action](../matching-r3/d12xa3_matching.py) uses ordered source IDs, validates a chronological nonnegative arithmetic transcript, allows reuse, requires each prefinal register at least once, maximizes the exact dyadic sum and then minimizes lexicographic ID order. The score frame and legal actions must stay fixed. This is not a claim about the rounded FP64 summation of some different runtime.

`encode(x,steps,z)` validates original types, checks the score range and stores a byte 128 + round(32z) for each matrix entry, including those masked out. Ties go to even. Endpoint bytes 0 and 255 are refused, as are nonfinite or unknown scores; no saturation, unknown scale or one-sided interval is silently accepted. For a valid byte c, q=(c−128)/32, assume the true edge lies in [q−1/64,q+1/64]. These dyadic endpoints are exact. The closed box is a **superset** of the literal encoder preimage: some exact half-step ties round instead to an adjacent even code. The box can also overstate uncertainty under correlated errors.

`decide(x,steps,raw,mode)` returns (nominal_graph, certified, challenger_or_None). A failed certificate is not a factual correction or an observed ground-truth loss. `select(x,steps,raw,full_scores_getter,mode)` uses a zero-argument getter on failure or endpoint codes; returns (graph, fell_back). This assumes a **trusted** code and original getter for the exact same source layout, scores, context and scale. Neither checks authenticity or freshness. A caller without such a getter should abstain on an uncertified code. Malformed data or an infeasible graph is not a rival: the typed solver raises ValueError.

### Exact box, one extra matching

Let g be the nominal winner and h any feasible rival. Write the advantage h−g as a sum of edge-score differences. Shared edges cancel. At every changed slot, h's edge is outside g, and its coefficient is +1; g's coefficient is −1. **One** corner, low at every edge selected by g and high at every other edge, simultaneously maximizes the advantage of every rival. This corner belongs to the closed Cartesian product. Hence g remains the first maximizer throughout the product iff the exact lex solver still returns g at that corner. A tying h can invalidate g only if h is lexicographically earlier. Failure yields an explicit changing corner, not necessarily a realizable unrounded input under another channel.

Example: two equal physical values have tied first-slot scores 0 and 0. The smaller ID wins and agrees with the actual graph, but the corner favors the other ID. Even actual scores 0 and 1/128 encode identically while changing the winner. Conversely at 0 and 1/32 the larger ID nominally wins; the closed box permits a tie at 1/64 favoring ID 0, although that endpoint would not round to the odd winning code. Both controls use a fixed second slot.

### Two sufficient tests

For local mode use all prices zero. In price mode assign zero to every ID except mandatory singletons in g. For each such ID i chosen at slot t take the nonnegative maximum of rival high scores minus i's low at t (zero when none). At every site require g to win locally at its low plus price against every other high plus price, including the smaller-ID tie rule. Use code units, so the rival's worst relative gain is one integer. Summing across slots establishes that g wins on adjusted totals. Every feasible graph collects at least the total of prices and g collects exactly that amount. Consequently removing prices cannot hurt g. An unadjusted tie requires all adjusted decisions tied at differing sites, so g remains first. Passing is sufficient only: the single sweep need not find feasible prices or exploit all global constraints.

## One bounded diagnostic

| Cohort | Rows | Wrong nominal | Local certified | Price certified | Exact box certified | Uncertified yet equal |
|---|---:|---:|---:|---:|---:|---:|
| Grid | 576 | 0 | 23 | 27 | 337 | 239 |
| Continuous lattice | 576 | 41 | 30 | 30 | 388 | 147 |
| m=2…6 | 640 | 7 | 53 | 57 | 514 | 119 |
| m=8,10,12,16 | 512 | 34 | 0 | 0 | 211 | 267 |
| All | 1,152 | 41 | 53 | 57 | 725 | 386 |

The first two and second two rows are separate partitions, not four disjoint groups. All three fallback procedures agreed with the original on every graph. The scalar exact mask DP checked nominal and extremal solutions through m=10. In the JSON counters, absent event keys represent zero.

| Warm sum of 32-row cell medians, ms | Full exact | Exact mask | Nominal only | Local + fallback | Price + fallback | Box + fallback | Encode alone |
|---|---:|---:|---:|---:|---:|---:|---:|
| m=2…6 |45.01|39.12|47.79|111.44|117.28|117.16|14.45|
| All |199.52|not run above 10|214.47|459.02|476.39|563.12|67.63|

Five rotated warm passes after one untimed pass through each 32-row cell. Validation, unpacking, decision, and required in-memory retrieval + recomputation included; file reads, original encoding and imports excluded. No remote-fetch latency modeled. Timings are from this campaign only.

**Payload, not RAM.** Dense FP64 matrices would occupy 2,015,232 bytes. Q8 uses 251,904 but is wrong on 41. Q8 for every record plus dense exceptions for every failed box would occupy 1,385,472; keeping either Q8 or FP64 with a one-byte tag per record gives 1,244,928, ignoring lookup metadata. Simply storing the lossless grid as Q8 and the entire other half as FP64 uses 1,133,568 bytes before tags, lower still. For fixed online decisions a cache of the decisions themselves can be simpler. No universal storage or runtime advantage.

## Exact material replay

CPU CPython 3.12.16 standard library, assertions enabled. Sibling [MA3](../matching-r3/README.md) at a8e789cc6c67881e3ca88c42b48f1b04d534f711. Its original exact inputs, seeds and mixed/flat supports are retained. Before timing, each Q8 byte was verified independently with exact rational ties-to-even arithmetic. No new split, fit or held data.

```sh
set -eu
sha256sum -c SHA256SUMS
d=$(mktemp -d)
cp ../matching-r3/d12xa3_mdata.py ../matching-r3/d12xa3_matching.py d12xa3_*.py dataset.json "$d/"
cd "$d"
python3 -B d12xa3_mdata.py --out data.json --threads 1
python3 -B d12xa3_qdata.py --input data.jsonl --out qdata.json --threads 1
cmp dataset.json qdata.json
sha256sum data.jsonl qdata.bin
python3 -B d12xa3_qtime.py --input data.jsonl --raw qdata.bin --out diagnostic.json --threads 1
```

The original MA3 input digest is `213f88313ccb9601edca823ecb5c95e673019b6e8a8dc2190f951c04859eb51d`, the Q8 bytes `a8170136f740ebe5f5488da382726021f70ba2367fd5badabf0bad20da46b647`. Compare controls and totals to [diagnostic.json](diagnostic.json); measured times are not byte-stable.

Independent audit of the frozen box and sufficient tests: 17,740 cases, 101,502 Fraction rival gaps and six endpoint/tie controls, receipt SHA-256 `efb3876ef0b69d43774521227d6ba86b9a3498a92cb44e17965e303f6be2d0c8`. No timing claim from that separate fixture.
