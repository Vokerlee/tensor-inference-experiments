# Shared arbitrary normalization survives a complete decoder pilot with a small quality loss

Three shared-normalization modes now execute complete cropped decoder
trajectories through12 ordinary C512/C256 convolutions. On the128px pilot,
S4/S8 trail their independently divided controls slightly and need more sparse
repairs. The shared frontend remains a component candidate; this single reused
development input does not establish a hardware energy win or a final policy.

## Matched trajectory and arithmetic

The existing original, raw symmetric8, zero-point8, S4/S8 and range/carry-S4
hybrid cases actually replay, matching prior final bits, quality and per-layer
work. The three new modes are normalized8, normalized9-s4 and normalized9-s8.
All use the same prepared W8 banks and early column/K inverse FP32 association.
Only the declared12 ordinary convolutions change; other decoder operations
retain their BF16 implementation.

The [source contract](2026-12-07-shared-normalization.md) observes current-row
absmax, forms containing arbitrary Sc and Sf=Sc/2, decrements the nearest-even
reciprocal by one ULP, and pays one FP32 normalization product per value.
An established round-to-odd carrier supplies two integer grid queries. Fine
codes have maximum magnitude254, unlike the old independent255 grid. Neither
old divided codes nor their full-network quality can be inherited.

S4/S8 reuse the existing positive HIGH-degree admission limit, without an
extra receiving matrix product or activation calibration. Matched normalized8
also prepares both queries to isolate the frontend; a production fixed8
encoder need not pay for an unused fine query/carrier.

## Complete128px pilot

| Mode | Raw output MSE | Image PSNR,dB | LOW vectors | Sparse128-component steps |
|---|---:|---:|---:|---:|
| Raw symmetric8 | 7.3570e-6 | 56.51670 | 393216 | 0 |
| Zero-point8 | 6.4262e-6 | 57.01299 | 393216 | 0 |
| Old S4 | 6.1539e-6 | 57.17050 | 393216 | 186252 |
| Old S8 | 5.1574e-6 | 57.86128 | 393216 | 685492 |
| Range/carry-S4 hybrid | 5.4473e-6 | 57.68113 | 393216 | 187344 |
| Shared normalized8 | 7.4401e-6 | 56.53138 | 393216 | 0 |
| Shared normalized S4 | 6.1783e-6 | 57.11898 | 393216 | 189272 |
| Shared normalized S8 | 5.3212e-6 | 57.75346 | 393216 | 692244 |

Relative to old S4/S8, image PSNR falls0.052/0.108dB, raw MSE rises0.40/3.18%,
and sparse work rises1.62/0.98%. Both shared adaptive cases exceed zero-point8
on this pilot's image PSNR and raw MSE. This is a measured trade-off, not an
accuracy guarantee or a predeclared acceptance threshold.

Normalized8 has slightly better image PSNR but worse raw MSE than raw8.
Clamped BF16 image conversion and raw output error need not rank policies
identically; retain both metrics. A frozen operator's nearly unchanged pooled
SSE also does not determine the complete trajectory's decision distribution.

## Paid work and representation

Each shared case visits37748736 source values and computes147456 row
reciprocals,37748736 FP32 normalization products, the same number of normalized
bit decodes, and75497472 integer queries. Old S4/S8 actually materialize two
FP encodings; these different arithmetic contracts do not establish native
operation latency from their CPU execution time.

Adaptive headers contain a FP32 scale and U8 selected degree:737280 logical
bytes per pass; matched fixed8 uses589824 bytes, with737280 reference bytes.
Selected sparse entries add135568/516700 logical bytes for S4/S8. K256
carriers would occupy352 packed bytes each; the actual I16 carrier, normalized
FP32 values and both INT32 candidate arrays are retained in the oracle.
Summed container bytes count visits, not memory peak or physical SRAM traffic.
Holding source rows until their range is known, packing, ports and output
scales remain paid implementation questions.

S4/S8 read24.23/88.61MB of padded W-row payload for corrections. Zero-point8
instead executes385732 offset vectors, with prepared weight sums:98.75MB if
read uncached per offset or1.573MB in the recorded once-per-context/batch
reuse count. Stronger cross-batch retention needs an explicit cache schedule.
Fewer correction instructions therefore do not by themselves imply lower
energy or less memory traffic. All candidates retain393216 LOW vectors.

## Preservation and incomplete larger comparison

The [capsule](statistics/2026-12-07-normalized-decoder-pilot/README.md) retains
all completed pilot cases, source snapshots, compact rows, final arrays,
commands and105 passing tests. Independent saved-evidence checks cover442368
output words,3145728 logical receiver rows and884736 source-trace rows.
They verify quality/count consistency, not a second neural forward or the
arithmetic of source values available only as hashes. Independent direct
source/receiving reconstruction remains the separate frozen48-operator gate.

A256px attempt was stopped during normalized S4 when Windows free space fell
below the4GiB guard. Its last report and available partial outputs/logs remain
explicitly interrupted. There is no final256px S4/S8 result or second-condition
result; partial completed controls are not substituted for that comparison.
Pilot peak RSS was1225036KiB with1800M/no swap/two CPU cores. No new models or
checkpoint copies were used. Larger fresh conditions and charged physical
source/weight/buffer service remain necessary before system-level claims.
