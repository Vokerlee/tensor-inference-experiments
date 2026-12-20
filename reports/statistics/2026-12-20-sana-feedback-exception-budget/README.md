# How many wide feedback exceptions fit in the SANA cohort?

The [SANA cohort and QKV replay](../2026-12-20-sana-cohort-qkv-release/README.md)
found a 512-row schedule with enough service for a one-beat
feedback format. The [bounded SANA FC2 replay](../2026-12-20-sana-fc2-feedback-precision/README.md)
verifies FP16 locally at its K8/K16 boundaries on the sampled
rows. Here the number and positions of wide exceptions are
specified before scheduling. The aim is to price a physical
fallback budget. We neither predict which native rows require
exceptions nor infer their distribution from the capture.

## Capacity, tags and scheduling

Use the same 1.5 MiB result arena, two-row bridge staging,
shared 32 B/tick DMA and 256 B/tick result port as the prior
512-row receiver replay. Preassign each exception to a particular
N128 result context and keep that assignment across the two
feedback boundaries. The other contexts use FP16-sized records.
Each narrow transfer pays one conversion tick per context.
Compare a range check fused in the write path to one
additional tick per context on the result service. This does
not model a global precision oracle or an extra matrix pass.

Reserve one packed tag bit per context, rounded to the result
line size. Each subgroup writes and reads a tag line before
reusing the address. This assumes supported partial-line
writes. Pay the full line service on each access. A local
exception occupies another 256 B in result memory. A global
exception stores the full FP32 representation in the backed
arena and uses the same DMA as RHS and QKV. Retain the largest
normalized prefix that fits after tags and fallback storage.
For an early first QKV tile, also offer reuse of its retired
normalization slots.

The original global route waits for both the saved data and
the matrix context before starting the reload. Additional
controls place the same number of exceptions consecutively
instead of spreading them across subgroups. The prefetch
variant reads the tags and expected global payload after the
save and before the active matrix context is ready. It holds
them in one reserved subgroup staging area, which cannot be
reused until the preceding reload completes. The reservation
uses the maximum number of wide contexts in a subgroup plus
a tag line. Consecutive placement is a schedule assumption
and includes neither an online regrouping nor its cost.

Verify the untagged 512-row reference and reuse the exact
deadlines from the prior QKV replay. Compare modeled final
Q/K export among schedules that meet the first-QKV-tile
deadline. The exact menu includes the original FP32 overflow.

## Results

A maximum of 1,511 local exceptions fits with tags and bridge
staging, out of 4,608 contexts per full cohort. This leaves
no space for a retained normalized prefix. All sampled
local counts through this limit finish before the best tested
exact plan at the 900,000-tick first-tile deadline and with
no first-tile deadline. This remains true with the paid range
check. At the maximum count, the phase finishes in 2,729,226
ticks versus 2,821,080 for the best exact phase. At the
900,000-tick deadline the tagged maximum-count plan finishes
in 2,975,968 versus 3,020,680 for exact. At the 650,000- and
800,000-tick deadlines, no tested tagged plan meets the
first-tile requirement. The exact schedule remains preferred.

Global exception timing depends strongly on their placement.
The following phased comparisons pay for range checking.

| Exceptions per cohort | Global, spread | Global, clustered | Global, clustered with prefetch | Spilled bytes |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 2,925,183 | 2,676,569 | 2,678,296 | 262,144 |
| 256 | 2,926,683 | 2,702,935 | 2,698,860 | 1,048,576 |
| 512 | 2,929,354 | 2,763,351 | 2,750,109 | 2,097,152 |

The original distributed schedules lose to the exact
comparison. The clustered schedules still win at equal global
byte counts. Prefetching into bounded staging gives modest
further gains in some clustered cases. It does not rescue
64 or more spread exceptions. This model shows that the
distribution of wide dependencies matters even at fixed
traffic and precision. It does not establish that actual
exceptions cluster naturally or can be cheaply arranged
to cluster.

For comparison only, the [short FC2 archive](../2026-12-20-grn-fc2-feedback-precision/README.md)
has one strict-budget row failure among 192 rows at the
two-write FP16 boundary. An oracle that knows this row can
protect it with two wide writes. No observed row overflows
FP16. This retrospective count is neither a prospective
selector nor a bound for production SANA inputs.

## Reproduction

Run `python3 scripts/sana_feedback_exception_budget.py --output /tmp/sana-feedback-exception-budget.json`.
The [spread control](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50578628450)
and the [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50578980482)
retain the verification evidence. The final [result](result.json)
is pinned at `snapshot/sana-feedback-exception-budget-20261220`
and reproduces the original spread schedules.
