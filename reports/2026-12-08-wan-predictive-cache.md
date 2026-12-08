# Predictive cache pairs: better local curves, weak strict-guard storage result

Known closed-loop predictive quantization improves some matched-rate source
curves on preserved Wan inputs. A bounded integer observer also enforces a
current-cell source-error limit. Under a strict P6 reference budget, however,
metadata consumes the measured storage saving. Neither result establishes
downstream accuracy, energy or a new predictive-coding principle.

## Actual cache-birth pairs and numerical boundary

Reuse the first/middle/last sampled-layer/occurrence subset from the
[exact-code comparison](2026-12-08-wan-cache-code-deltas.md): 21 native calls,
three old clips and 3,808 unique G128 cell pairs. Take the final temporal
window's last two current frames. They are the birth pair for calls with at
least two current frames. Exclude spatial padding and deduplicate pixels.
One-frame rebasing and other cache-lifetime cases are not tested here.

For source cells `a, b`, encode an anchor `a_hat`, then form the FP32 residual
`r = b - a_hat`. Quantize `r` from its current range, decode, add to `a_hat`
in FP32 and cast to the explicitly defined BF16 consumer view. Anchor width
is fixed before `b` arrives. No original full-precision anchor is needed for
the deployed closed-loop step. Open-loop `b-a` is an offline ablation only.

With exact arithmetic, the newer-cell error is the residual's quantization
error. The prototype additionally checks the actual FP32 subtraction/addition
and BF16-store terms. The older anchor's error still exists and matters to
later convolutions. This familiar DPCM property does not imply network-level
cancellation or justify discarding either frame's error.

## Compare equal rate before assigning credit

Independent cells use two class12 headers; predictive components use two
INT16 POT exponents. Budgets include sixteen-cell cohort packing and 32-byte
alignment. Fixed widths are policy settings, without per-network calibration.
All 36 independent static width pairs from 2/3/4/5/6/8 bits are compared.
The following controls are the best static pairs at the same or lower pooled
budget; choosing them retrospectively is a comparison bound, not a controller.

| Policy | Budget, bytes | Source SSE | Same-budget independent control | Control SSE |
|---|---:|---:|---|---:|
| Closed-loop 6+4 | 624,576 | 1,264.67 | 5+5 | 1,445.12 |
| Closed-loop 4+2 | 380,864 | 17,938.06 | 3+3 | 27,260.24 |

The source-SSE improvements are **12.49% and 34.20%** respectively. They are
local rate/error points, not video-quality measurements. In particular, 4+2
still has much greater source error than P6 and cannot be advertised as a
P6-quality replacement.

## A concrete current-data integer observer

Fix the anchor at six bits. For the current newer cell, compare DIRECT6 with
DELTA2/3/4. One FP32-residual eight-bit code plus continuation information
supplies the three coarser RNE candidates exactly; this sharing reproduces
independent current-range rounding. It is an existing representation mechanism.

The final observer reads original/restored BF16 words. Signed mantissas and
POT shifts give conservative fixed-point intervals; endpoint differences and
integer squared sums bound source SSE on the current P6 scale. Unsafe ranges
are rejected. Word equality, signs and subnormal sticky behavior are explicit.
No FP32 subtraction or FP32 squared-error accumulation is needed **inside this
observer**; candidate construction still uses the stated floating arithmetic.

With six fractional error bits, accepted-domain magnitudes fit seven bits and
the squared-norm sum fits twenty bits. The software uses wider integers for
validation. This is known interval arithmetic implemented as a controller
reference, not a new theorem or synthesized circuit.

Choose a delta only when its upper source-SSE bound does not exceed the P6
reference's lower bound; otherwise retain DIRECT6. Fixed anchor6 matches P6
for the older cell. The guarantee concerns current source SSE. A different
error direction can still worsen a receiving multiplication, change runtime
path choices or alter the generated result.

## Costed strict-guard result

Four legal modes need two bits per pair. The budget charges component
exponents, a four-byte cohort offset and 32-byte alignment. Six-fractional-bit
guard totals are:

| Policy | Budget, bytes | Source SSE |
|---|---:|---:|
| Independent P6 | 746,432 | 341.97 |
| Integer guarded predictor | 748,416 | 320.55 |

The source error improves 6.26%, but storage **increases 0.27%**, before actual
decoder, random-access and lifetime costs. Only 156 of 3,808 pairs select a
narrow residual. The proposed observer additionally pays 1,462,272 candidate
scalar queries and 1,949,696 error-value evaluations, shared-normalization
setup, residual arithmetic and decoded BF16 views. Those are logical work
counts, not target cycles or energy. A source proof does not make that work free.

Repricing the selected code fields alone gives just **5,488 bytes** of saving
before any added metadata, 0.74% of the P6 packet budget. The four/eight-bit
observer precisions give 5,152/5,648 bytes respectively. These exact
[code-body counts](statistics/2026-12-08-wan-predictive-cache/selection-ceiling.json)
hold the reference's other components fixed. They do not bound an independent
header compressor or another predictor, but show why metadata tuning of the
current strict selector is a weak main optimization target.

## Verification, missing evidence and next decision

An exact integer oracle tests all 65,280 finite BF16 words through selected
identity/neighbor/sign-flip cases: 587,334 valid interval rows agree, 196,014
out-of-domain rows are rejected, and four nonfinite rows are rejected. Real
mixed cells separately pass FP64 checks. All 11,424 real selections across
the three guard precisions agree with the preliminary FP32-based observer.
This is not exhaustive enumeration of all mixed BF16 vectors.

[Complete statistics and executed code](statistics/2026-12-08-wan-predictive-cache/README.md)
retain every policy, per-cell SSE, mode, interval, resource record and matched
control. Completed campaigns stay below 821 MB with zero high/max/OOM events.
Initial failed implementation attempts produced no published measurements;
the capsule contains the complete clean runs after correction.

The pair codec and its variable offsets are not integrated into a native cache
reader. Anchor dependency, T1 rebasing, late receiving quantization/range
generation, ports and physical service remain unpaid. Source inputs come from
the native baseline, not a modified P6 trajectory. Receiving weights are not
present locally; no receiving-error or complete-network replay was performed
and no weights were downloaded.

Retain the matched-rate points and reusable bounded observer. The strict P6
version does not warrant a complete-network run for storage savings alone.
Further predictive work needs a concrete receiving-quality or finite-service
question, rather than a claim that generic DPCM or adaptive prediction is new.
[Existing activation-prediction disclosure](https://patents.google.com/patent/US11516473B2/en)
is a relevant technical comparator, not a hardware-energy measurement.
