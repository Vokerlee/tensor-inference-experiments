# Same endpoint decisions without a deferred carrier pass; real FFN output gains

Current-range headers reproduce all previous endpoint decisions while removing
the deferred carrier reread from the proposed schedule. The resulting signed
receiver improves all six sampled LTX FFN outputs versus shared-half-step
admission. Uniform affine9 remains more accurate and requires additional array
passes. This is a measured local quality/work frontier, not a proven physical
energy reduction or complete-model result.

## Header dependencies and exact source identity

The [reduced-endpoint screen](2026-12-07-endpoint-refinement.md) obtains fine
integer endpoints by reducing the source's half-step queries, then rereading
the retained carrier to count endpoint tails. Instead, use the already observed
floating-point range before that query stream. For row values `x`, define
`l=min(0,min x)`, `u=max(0,max x)` and let `S` be the original containing affine8
FP32 step. Monotone FP32 division and nearest-even rounding give the fine
endpoints `lo=RNE(2*FP32(l/S))`, `hi=RNE(2*FP32(u/S))`.

The coarse zero point already computes `FP32(-l/S)`. The implementation exposes
and reuses that quotient, then performs **one additional `u/S` division per row**.
Both endpoint queries therefore precede the value-query stream. It can count
balanced/lower/upper HIGH degrees together; two additional counters capped at5
preserve every degree4 admission and qualifying minimum/tie. The proposed two
extra three-bit counters, header registers, scalar division latency and two
additional tail comparisons per value remain real services. NumPy materializes
arrays; no hardware streaming or port implementation is claimed.

Across all336 entries/364 groups/29,687,808 original source values, every
LOW/HIGH/center/step/mode/full-code identity, per-row error and nonservice
statistic exactly matches the previous endpoint campaign:

| Additional endpoint work | Reduced endpoints | Current header |
| --- | ---: | ---: |
| Integer endpoint comparisons | 59,127,808 | 0 |
| Tail comparisons | 44,931,968 | 59,375,616 |
| Proposed extra packed-carrier reads | 33,698,976B | 0 |
| Header FP32 divisions | 0 | 123,904 |
| Header fine integer queries | 0 | 247,808 |

The table compares additional endpoint work; original range, normalization,
coarse/fine queries and metadata are common. It is not a measured traffic or
energy reduction. Different division/compare/read costs cannot be summed as
equal-cost operations. SANA/attention's previously weak gains remain unchanged.

## Signed receiver and fixed real weights

The receiver uses signed-byte LOW, degree-bounded HIGH and a row center
simultaneously. It merges `LOW*W +256*HIGH*W +center*SUMW` in integers before
FP32 source scaling, FP32 weight scaling, ascending-K accumulation and FP32
bias. HIGH is sparse, at most4 entries per K256 row, with magnitude at most2
for preserved balanced rows. Every merged product matches a direct INT64
reference; its final integer magnitude remains below2^24. SUMW is prepared
weight information, and its context access need not be a new SRAM read per row.
Native I8 execution and sparse/offset services remain hardware proposals.

All twelve fixed calls reuse four sampled rows, the original six entire native
weight hashes, K256/N128 prepared W8 banks and native biases. Each selected
source exactly matches the336-entry header campaign. All six old policy
outputs, product chains and work counters independently reproduce. No extra
receiving product selects precision; comparator products are offline checks.

## Actual pooled FFN outputs and demands

Sum only within the six FFN calls; the six attention outputs remain bit-identical
to the previous shared-half-step policy because these calls add no endpoint
admissions. Broader attention sources had only eight new admissions.

| Policy | Pre-store SSE | Fixed-gate SSE | BF16/native SSE | HIGH array vectors | Sparse128 steps | Offset128 vectors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous two-DIV hybrid | 96.903562 | 55.440457 | 107.960090 | 0 | 72,032 | 15,200 |
| Shared half-step | 34.631184 | 26.586745 | 41.380415 | 0 | 47,072 | 29,632 |
| Header endpoint | 28.654060 | 24.332545 | 35.653536 | 0 | 80,192 | 29,632 |
| Uniform symmetric9 | 96.619680 | 58.160132 | 107.557074 | 15,200 | 72,032 | 0 |
| Uniform affine9 | 24.884862 | 23.041937 | 35.087976 | 18,208 | 67,264 | 49,152 |

Header endpoint improves FFN pre-store SSE **17.26%** against shared-half-step;
each of the six calls improves13.79–22.55%. Fixed-gate SSE improves8.48% and
BF16/native SSE13.84%. Sparse steps increase70.36%, so this is not dominance
over the previous policy in cost and quality together.

Against uniform affine9, endpoint pre-store error is15.15% larger, fixed-gate
error5.60% larger and BF16/native error1.61% larger. The latter is not a task
accuracy comparison. Endpoint removes18,208 HIGH array vectors: sampled fixed
array egress falls34,488,320 to25,165,824B, a27.03% reduction. But sparse-row
payload demand rises8,609,792 to10,264,576B before any weight-row cache or
coalescing, and other metadata/partial-sum services remain unpriced.

## Conditional service comparison, not invented energy

Relative to uniform affine9, the measured FFN event changes are:

-18,208 HIGH array passes, +12,928 sparse128 steps, -19,520 offset128 vectors.

Let `c_H`, `c_S`, `c_O` denote unknown complete energy per corresponding event,
with their associated data movement/merge service included consistently. Let
`Delta_other` include changed source normalization/queries, header, formatter,
holding, packing and scheduling
costs. A conditional event model gives
`Delta_E=-18208*c_H+12928*c_S-19520*c_O+Delta_other`.
Do not charge array egress again if `c_H` already includes it. SUMW residency,
coefficient-dependent arithmetic and sparse partial-sum ports affect these
coefficients. The source-stage FFN header work occurs once per1,536 sampled
K-group rows; receiving counts include their32 output-panel visits. Mixing
those reuse levels would misprice the controller.

The sign of this expression is unmeasured, and local errors differ between the
policies. No equal-quality energy victory follows. First preserve the actual
128-FP32 output-port contract, validate buffer/partial-sum service and price
the physical paths; full-network quality must then meet a common target.

## Independent audit and remaining research

The new audit imports no endpoint producer, sparse receiver or producer metrics.
It reconstructs direct source queries and uses dense exact integer products,
then the specified FP32 retirement order. All196,608 new final output words,
7,864,320 integer words, partial hash chains, BF16/native/gate statistics and
work counters match. All six full weight hashes and prepared banks reproduce.
Thirty-one tests cover prior contracts, header ties/scales, simultaneous
offset/HIGH, integer values above2^23, zero weights/SUMW, degree overflow and
independent service counters. All actual runs use200MiB/no swap/one CPU and
zero OOM events, without Torch or downloads.

The [immutable capsule](statistics/2026-12-07-header-endpoint-receiver/README.md)
contains every scalar/row statistic, source version, test and resource record.
The next gate is a receiver compatible with the specified FP32 array outputs,
plus a complete resident-versus-streamed correction-service/buffer account.
Generic shifted slicing and header-query algebra are established mechanisms;
runtime activation formats already have substantial prior art. A practical
combined controller and its full-task/physical benefit remain unproven.
