# Causal source queries and producer-order buffering

An FP32 extension of the existing continuation reference preserves direct
receiver codes when producer128 cells are joined into K256 groups. This solves
a numerical contract gap without silently casting the source to BF16. It does
not establish a new rounding principle, a new quantization algorithm or an
energy gain. Producer order strongly changes the buffer comparison.

## Numerical gate

Eighteen existing native ConvNeXtV2-Tiny operands contain 8,580,096 FP32 values.
Each is split into arriving channel panels of 128 values. Only encoded cells,
their packed continuation bits and FP32 maximum headers cross a panel boundary.
After all cells of a receiver group arrive, integer recoding reproduces direct
nearest-even quantization of original values on its containing POT grid. Logical
tails are explicitly zero-padded; all-zero cells do not force a live range.

Every output code and exponent matches an independent direct FP64 reference
for each width 2/4/6/8: 72 operator/width cases, or 34,320,384 queried source values.
The source is not reconstructed for arbitrary nonlinear/vector consumers. The
caller must acquire any required original statistics before lossy encoding.

|Receiver width|Changed codes after dropping continuation|Changed codes after first casting original FP32 to BF16|
|---|---:|---:|
|2|2418|2463|
|4|131046|22041|
|6|884201|64958|
|8|534389|217519|

These are intentional controls on the same local source values, not task errors.
The BF16 cast can also change the selected range. Plain bytes can double-round
at coarse midpoints; a spare bit preserves which side the original occupied.
This rounding-information idea is established prior art; its reuse and the
explicit FP32 header/byte contract are the implementation change here.
Native CUDA BF16 contracts are unchanged.

## Source-only lifetime gate

The ledger admits one 128-value vector per abstract step. A ready encoder services
one or two vectors per declared step; every incoming vector is staged and read,
with no assumed same-step bypass. Completed byte-slot output and INT16 group
scales remain live until statistics finish. Carrier staging requires an extra
producer-rate fine encoder plus integer recoding. Equal abstract service counts
do not make those circuits equal in latency, area or energy.

For M=3136, C=384, the final valid-byte source plus group scales is 1,216,768B.
Peak source-only live bytes under the explicit schedules are:

|Producer order|Declared service vectors/step|Raw FP32 staging|Continuation staging|Producer panel visits|
|---|---:|---:|---:|---:|
|All rows per channel panel|1|2415104|1273236|3|
|All rows per channel panel|2|1606144|1216786|3|
|32-row tiles, then channel panels|1|1229376|1217364|294|
|32-row tiles, then channel panels|2|1221248|1216786|294|

Rows tiled by 32 reduce the raw-source peak substantially. Repeated producer
panel visits are not automatically repeated external weight loads: resident
weights or another legal loop order can strengthen this ordinary alternative.
Conversely, assuming that reuse is free without a compatible buffer allocation
would also be unjustified. The carrier advantage is therefore conditional on
order, retained state, encoder resources and other simultaneously live operands.

Deferred carrier retention for this source is 1,392,384B and keeps future 2–8-bit
query support; eager finalized8 drops that capability. Across all eighteen
sources, the deferred format totals 9,920,736B, versus 8,660,928B finalized source8.
Storing query flexibility costs bytes and recoding work. Source writes, reads
and optional final materialization are explicit in the capsule. Lower requested
widths still use byte slots in this reference; no 4-bit traffic gain is assumed.

## Scope and reproducibility

The local gate alone does not establish exactness along a changed network.
A subsequent complete-network substitution now checks the actual modified
trajectories for early8-a, early8-w and shape-hybrid4 on the same 100 parent inputs.
All 5,400 receiving records and complete logits are byte-identical to their
audited parents. Of these calls, 4,200 use early source coding; every source
code, exponent and width matches direct coding. A one-image smoke also passes.
Thus this representation adds no numerical change on the tested trajectories.

The checker uses the parent's receiver implementation and compares its saved
outputs; it is an equivalence gate, not a second independent integer oracle.
The parent has a separate independent whole-network audit. Direct source coding
inside this checker is offline verification work, not a proposed controller
operation. Native outputs match before substitution for all inputs and after
restoration for the first input. No new quality sample or energy result follows.
Full statistics, code identities, logits/labels and logs are in the
[network-equivalence capsule](statistics/2026-12-05-producer-network-equivalence/README.md).

Strong independently scaled producer-vector alternatives require scaled partial
accumulators or reconciliation inside a wider single-scale reduction; that
hardware choice must also be compared rather than presumed unavailable.

Source-only peaks exclude original norms, producer operands, current weights,
result banks, transaction alignment and physical ports. Abstract steps are not
clock cycles. All per-row differences, code histograms/hashes, exponents, 216
schedule records and logs are in the
[evidence capsule](statistics/2026-12-05-producer-range-join/README.md).
