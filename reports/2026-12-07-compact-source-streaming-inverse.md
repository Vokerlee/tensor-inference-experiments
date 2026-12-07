# A compact-source late-inverse control reproduces the frozen receiver

The unchanged local affine8/local-W8 control now has an executable path that
prepares compact source codes once, reuses them across output panels and
streams the F2 inverse through eight declared FP32 planes. On all twelve saved
ordinary C512/O512 operator cases, source/header identities, receiving output
hashes, work and metrics match the previous late-inverse control exactly.

This establishes a stronger numerical and capacity control for subsequent
dynamic algorithms. Source caching, retained horizontal transforms and late
inverse are established techniques. The result is not a new quantization
principle, whole-network quality result or measured hardware energy saving.

## Source preparation and actual receiving execution

Each source is sixteen BF16-exact6x6 patches. Their four F2 subwindows give
U64 windows. Window-local horizontal retention computes the same current
FP32 graph without retaining a full transformed FP32 source. Current local
K256 min/max quantization produces signed8 codes, FP32 scales and INT16 centers;
no activation calibration or changed weight quantizer is introduced.

The source cache stores all16 coordinates in signed8, with524,288 code bytes
and12,288 scale/center bytes per operator case. It is prepared once and reused
by four output panels. All6,291,456 codes and24,576 scale/center rows match the
earlier source identities. Both source scaling and weight scaling retain their
original FP32 order after integer affine correction.

Actual products use contiguous K256/N128 weight banks. The eight-plane inverse
retains four spatial outputs, two vertical states, one K accumulator and one
current product. A provider fills one already scaled coordinate/group product;
K groups are summed in ascending order before the same left-associated inverse.
The collector returns a read-only arena view. Output windows are copied directly
into the external4x4 output sink, without a separate full-panel reshape copy.

Every output word matches the previous local-quantizer late-inverse control:
1,572,864 words in total. Work counters and error metrics also match exactly.
The source probe retains independent FP64 checks of12,582,912 bounded integer
partial-product values; those verification products do not choose precision.
Twenty-nine focused tests include wide-exponent association, incomplete provider
rejection, capacity limits, cache identities and BF16 storage validation.

## Explicit local capacity scenario

The two matrix arguments share2MiB ARG, and the receiving state has2MiB RESULT.
The probe conservatively charges disjoint source patches, a current weight bank,
all source headers, declared scratch/control and an extra512KiB reservation.
That extra reservation is a scenario parameter, not a measured im2col buffer.

| ARG component | KiB |
|---|---:|
| Disjoint BF16 source patches |576|
| All-coordinate INT8 codes |512|
| Source scales and centers |12|
| Current W8 bank |32|
| Current weight scales and INT16 sums |0.75|
| Declared transform/encoder scratch |64|
| Scalar control |4|
| Extra im2col scenario reservation |512|
| Total |1,712.75|

The total is1,753,856 bytes. The eight result planes occupy262,144 bytes;
two provider scratch planes plus4KiB add69,632, giving331,776 declared RESULT
bytes. These are disjoint64B-aligned capacity reservations. The provider scratch
is declared explicitly; Python/BLAS and independent verification allocations
are not a proof of an implemented hardware allocator or pipeline.

Each operator case loads128 weight contexts:4,194,304 logical W-code bytes,
65,536 scale bytes and32,768 sum bytes. The fixed128-FP32 result interface still
exposes4,194,304 bytes per case. The external probe output sink is524,288 FP32
bytes and remains outside the collector arena; actual output commits are paid
separately. Native INT8 support, bank ports, gathering, programming latency,
vector-unit issue capacity and general-memory graph residency remain unproved.

## Comparison boundary

Retained horizontal preparation uses32UC FP32 additions rather than48UC for
the direct rematerialized graph. Encoding/range work remains16UC values and
local source headers. Generic reuse across four N panels must be granted to a
strong baseline; it is not a benefit unique to an adaptive normalizer.

The earlier [unchanged-quantizer late-inverse control](2026-12-07-common-k-factor-controls.md)
already showed essentially the same receiving error with416 rather than464
output-stage scalar operations per array vector. This probe preserves that
contract while making compact source retention and inverse storage explicit.
Those unweighted operation counts do not measure accelerator cycles or energy.

The [existing six-plane raw-source schedules](2026-12-06-six-vs-twelve-retention.md)
and [charged source/weight retention study](2026-12-06-supported-winograd-schedules.md)
remain stronger physical comparisons than materializing every product. A full
compact source occupies more ARG space than a current-column cache. It can
therefore reduce repeated encoding but shrink cohorts or displace weight banks.
Likewise, an eight-plane inverse can introduce extra product copies even while
reducing inverse additions. Neither capacity fit nor fewer transforms proves
lower total traffic or energy.

A useful next test must track actual source/weight lifetimes, result reads and
writes, and streaming consumption of the final K partial. It must compare
available source-cache/weight-retention modes with unchanged quantizers before
attributing savings to a new dynamic precision policy. The article-derived
numerical-contract validation remains relevant when these schedules are changed.

The [capsule](statistics/2026-12-07-compact-source-streaming-inverse/README.md)
retains every per-case reservation, work/error record, identity, source snapshot
and log. Peak probe RSS is93,168KiB under200MiB/no swap/one CPU; no Torch, new
model, complete neural trajectory or saved output-tensor copy was required.
