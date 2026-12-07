# A cheaper binary source representation does not win the full decoder comparison

The shared-source binary S4 policy now executes inside complete cropped
SANA DC-AE decoder forwards. Admitting fine-grid codes that already fit one
byte improves both256 px results, but the resulting policy still trails
zero-point8 in both raw MSE and image PSNR and needs substantial sparse W-row
reads. Retain the frontend and all negative cases; this is not the selected
quality/work combination.

## Executed policies and controls

The [frozen gate](2026-12-07-nested-binary-precision.md) introduced one current-row
round-to-odd carrier with two exact binary8/9-bit queries. The fine step Sf
contains the current absolute maximum within254 Sf; the coarse step is2 Sf.
One LOW array row is used; fine HIGH corrections are limited to four entries.
The legacy rule requires positive HIGH degree. A separate Z0 rule also chooses
the fine grid when all its codes fit signed8, so no HIGH correction is needed.
Binary8 always uses the coarse grid. All three execute both integer queries.

The selected exponent is explicit metadata. A zero HIGH count alone cannot
identify whether coarse or fine scale was chosen. The tiny-scale occupancy
case, where fine is nonzero and coarse rounds to zero, is supported by Z0;
the legacy comparator retains its stated occupancy restriction.

Each run executes original, raw symmetric8, zero-point8, arbitrary S4/S8,
the existing range/carry hybrid, binary8 and both binary S4 rules. Old controls
are actually replayed and match their output/metric/count identities. All
12 ordinary full-K256/N128 convolutions change, without fitted activation
calibration or an extra receiving decision GEMM. Subsequent layers consume
changed activations. These are prior cropped development inputs, not new
prompts, original-resolution generation or FID validation.

## Fresh output quality and correction work

| Policy | Image PSNR, condition0 /1 (dB) | Raw MSE, condition0 /1 | Sparse128-component steps, condition0 /1 |
|---|---:|---:|---:|
| Raw symmetric8 | 56.727 /48.864 | 6.673e-6 /4.699e-5 | 0 /0 |
| Zero-point8 | 57.479 /50.199 | 5.532e-6 /3.318e-5 | 0 /0 |
| Arbitrary S4 | 57.507 /49.990 | 5.497e-6 /3.530e-5 | 749066 /539330 |
| Arbitrary S8 | 58.018 /50.935 | 4.800e-6 /2.765e-5 | 2714408 /2479958 |
| Range/carry hybrid | 57.729 /50.912 | 5.164e-6 /2.755e-5 | 748924 /538290 |
| Binary8 | 55.027 /46.723 | 1.063e-5 /7.979e-5 | 0 /0 |
| Binary S4 | 56.934 /49.895 | 6.444e-6 /3.596e-5 | 1877322 /1778936 |
| Binary S4/Z0 | 57.261 /49.978 | 5.856e-6 /3.525e-5 | 1877640 /1780402 |

All non-original cases issue1572864 LOW array vectors. Z0 improves over binary
S4 by0.327/0.083 dB, yet remains below zero-point8 by0.218/0.221 dB. Its sparse
W-row reads are240337920/227891456 B. Zero-point8 instead performs1542936/
1542488 offset vectors and can cache prepared sums. Different arithmetic,
observer/encoder and memory costs prevent inferring universal energy dominance
from these counts. There is no demonstrated quality/work advantage here that
justifies promoting the binary policy as the leading method.

## A locally repair-free decision is not a global free improvement

Z0 selects6295/6231 source rows with a fine grid but no HIGH repair, about1.07%/
1.06% of source rows. For fixed source values, nearest rounding to the nested
fine grid cannot increase ideal scalar quantization error. This fact does not
guarantee lower receiving-output or final-network error: existing errors,
rounding and subsequent nonlinear operations interact.

The128 px pilot demonstrates the limit directly: image PSNR falls from57.012
to56.971 dB and raw MSE rises when Z0 is enabled. Both256 px cases improve.
Further, total sparse work rises318/1466 steps on the two256 px inputs because
later source rows change. The new decision itself adds no HIGH step, but that
does not freeze the downstream trajectory or bound total work. These results
do not independently identify an error-cancellation mechanism.

## Source costs, validation and implication

Each binary preparation decodes150994944 FP32 source values and performs
301989888 integer queries at256 px. The proposed K256 carrier occupies352 B
plus metadata; the oracle retains INT16 carriers and full INT32 candidates.
Logical headers use one signed-byte selected exponent, plus a HIGH-count byte
for adaptive policies and two bytes per exception. Binary8 could omit the fine
query in a stronger hardware implementation; the reference does not.

These are source representation counts, not a physical packed pipeline or
clock/energy measurements. Range buffering, metadata ports, packing and sparse
service remain paid. Upstream BF16 source storage is retained; smaller headers
do not establish reduced GENERAL traffic. Proposed INT8 support remains
unconfirmed on the target array.

The [capsule](statistics/2026-12-07-binary-decoder/README.md) contains every case,
final array, compact flag/exponent trace, command and resource log. Three
independent audits reconstruct policy decisions/scales/work and recompute
quality from saved outputs; they do not recover source codes from hashes or
independently rerun the network. All130 affected tests pass, including dense
integer receiver comparisons, signed-byte fine cases, tails, asymmetric C/N,
tiny-scale occupancy and deliberate missing-cost/false-metadata rejection.

Keep one-carrier source sharing and explicit selected-grid metadata as reusable
components. Separate their benefit from the quality loss of binary scales.
A subsequent comparison can retain arbitrary current scales and share one
normalization stage; it must declare reciprocal/product rounding, verify both
queries independently and pay that floating normalization. Binary S8 already
failed the frozen gate, so another binary degree sweep is not justified.
