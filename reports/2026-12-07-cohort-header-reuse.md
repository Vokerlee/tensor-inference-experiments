# First-panel headers remove repeated range observation without full code caching

Current-row and current-column affine8 providers can retain only the scales
and zero-point centers observed during the first output-panel visit. Later
panels recompute coordinates and codes using those headers. Four complete
campaigns preserve every source row and corresponding output bit on the same
twelve frozen C512/O512 operators. This strengthens the source-rematerialization
comparison; it is established metadata reuse, not a new quantization principle.

## Lifetime and arithmetic contract

Each provider processes one immutable source cohort. First-panel observations
come from the original live zero-containing affine8 encoder. The provider
stores one FP32 step and one INT16 center per transform coordinate, source
window and K group. Later encoding follows the original FP32 division, rounding,
zero offset and clamp order. Reciprocal multiplication is not substituted.

No earlier input, per-model calibration or changed tensor supplies the headers.
A new provider owns a fresh table. Complete context/row ordering prevents a
later panel from preceding the first. Duplicate, uninitialized and closed
header accesses are rejected. The initialization bitmap is offline verification
state; a physical readiness mechanism needs its own contract.

With64 windows and two K groups, the complete table has2,048 entries and costs
12,288 bytes. It replaces local column headers rather than duplicating them.
The current column still retains four coordinates for one K group early or
both groups late. The alternative direct provider retains no window-sized code
cache. All other source, weight, scratch and extra reservations remain paid.

| Source mode | Retained code/header bytes | ARG reservation, bytes |
|---|---:|---:|
| Direct, either inverse |12,288|1,229,568|
| Current column, early |77,824|1,295,104|
| Current column, late |143,360|1,360,640|

These capacities use the same disjoint BF16 source patches and512KiB extra
scenario reservation as the preceding [local-header proof](2026-12-07-current-affine-source-lifetimes.md).
They do not establish adjacent-rectangle ownership or physical encoder ports.

## Observation savings and remaining work

Across twelve cases, range-observed values fall from25,165,824 with local
headers to6,291,456 with cohort headers, equal to one full-cache preparation.
Encoding still visits25,165,824 values. Source additions remain75,497,472 direct
or50,331,648 with columns. Header reuse therefore removes repeated observation,
not repeated transforms, division or code generation.

Headers are written once. A direct later row reads its header once for both
encoding and receiving. Column preparation reads headers to encode its rows;
subsequent receiving contexts read them again. Avoiding that second read would
require another explicitly retained register/table arrangement.

| Logical cache actions over12 cases | Writes, bytes | Reads, bytes |
|---|---:|---:|
| Direct, cohort headers |147,456|442,368|
| Column, cohort headers |25,313,280|26,198,016|
| Column, preceding local headers |25,755,648|25,755,648|

Column read-plus-write bytes are unchanged under this declared access scheme:
saved repeated header writes are exchanged for later encoder reads. This is
not a reduction in total cache byte-actions. Different physical read/write
costs remain separate. Direct mode adds metadata traffic relative to its
previous cache-free provider. Neither case establishes measured hardware energy.

Weight contexts, fixed FP32 array egress and inverse access traces match their
controls:1,536 contexts and50,331,648 egress bytes per campaign; RESULT access
bytes remain226,492,416 early or163,577,856 late at the measured G2 cohort size.

## Evidence and next integration boundary

All four campaigns execute clean public source
`74cc847bd114f8604118a1e05fa790fcd33223fd` under200MiB/no swap/one CPU. Each verifies
1,572,864 output words and independent FP64 checks of12,582,912 integer-product
words. Peak RSS is93,432–94,056KiB. No new input, full-network trajectory,
Torch/model construction or stored output/intermediate tensor copy is involved.
Sixty affected tests pass. Independent audits reconstruct source/header counters,
aligned ARG layouts and RESULT trace hashes. Prior local-header evidence still
passes; four deliberate missing-read/range/capacity corruptions are rejected.
The [capsule](statistics/2026-12-07-cohort-header-reuse/README.md) retains eight
reports and twenty-three attachments; all31 Git blobs verify.

This closes an overly weak observer-cost comparison. A useful next combination
must integrate the strongest measured adaptive precision/correction scheme with
source retention, weight residency and inverse service. Reusing an invariant
header alone does not establish that algorithm, its full-model quality or its
system energy advantage.
