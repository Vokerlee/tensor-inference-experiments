# Identical local FP8 statistics can conceal different full receiving losses

Two valid BF16 inputs quantize to the same scaled E4M3FN codes and have the
same source histogram, range, energy and pointwise residual squares. Their
exact receiving squared errors nevertheless differ by more than a factor of
two on the same complete stored receiver. An absolute budget between these
losses requires different decisions. This is a concrete information test,
not a new quantization algorithm, a population failure rate or a neural-quality
result.

[First frozen hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49600808054),
job `152743279545`, attempt 1, source
`a79bc36d309dae5b10b79ea283908dd688fa71b2`.
[Complete records and original log](statistics/2026-12-15-balanced-fp8/index.json).

## Native front-end inputs and the fixed receiver

The logical source has 192 coordinates and 64 zero padding coordinates.
Each active value is either `191/128` or `193/128`, with 96 occurrences of
each. These are exact BF16 words. The true least covering power-of-two scale
is `2^-8`; nearest-even E4M3FN conversion returns value 384, code `0x7c`, for
every active coordinate. Reconstruction is exactly 1.5. Padding uses zero.
The full finite codebook is independently decoded, rather than assuming the
desired code in the audit. Its format parameters follow the existing
[FP8 interchange specification](https://arxiv.org/html/2209.05433v2).

The two arrangements are fixed by the previous experiment's stored frame:
evaluate all 192 exact Rayleigh quotients, select the minimum and maximum
(ties use the first index), then assign half each sign by coordinate order.
Selected columns were 5 and 3. No extra patterns, amplitudes, layers or inputs
were searched after observing the receiving losses.

The receiver has 768 outputs and logical K192. It is the same saved INT8/FP32-
step W8 reconstruction as the parent scope experiment. This is not its original
trained weight tensor or an admitted native FP8 RHS. Receiving arithmetic in
this diagnostic is exact real arithmetic on those finite coefficients.

## What agrees and what differs

Both inputs have exactly equal:

- Complete source histogram, maximum, minimum, sum and squared norm.
- Current scale, FP8 code vector and reconstructed operand.
- Residual sum, residual SSE `3/256`, and every coordinate's residual square.
- The saved receiver's diagonal-weighted residual energy.
- The parent global source-norm receiving interval.

Equality of the complete residual-square vectors also implies equality for
every fixed diagonal residual-energy metric. It does **not** imply equality
of arbitrary position-dependent source observations.

| Record | Approximate receiving SSE |
|---|---:|
| Low-direction arrangement | 0.0203 |
| High-direction arrangement | 0.0564 |
| Common diagonal-weighted residual energy | 0.0217 |
| Absolute-budget midpoint witness | 0.0384 |

These are hand decimal readings; the archived exact rational endpoints and
all output coordinates are authoritative. At the recorded exact midpoint,
the FP8 candidate passes for the first arrangement and fails for the second.
The midpoint is an existence witness declared by the frozen protocol, not
a free live threshold, calibrated operating point or measured admission rate.

Thus a selector retaining only the listed observations cannot reproduce both
decisions. A safe higher-mode fallback remains possible; reproducing the exact
cheapest feasible action is a stronger optional contract. A selector may also
read or retain additional ordered-source information. This experiment supplies
neither an acquisition lower bound for all observers nor a cheap new observer.

## Complete verification and scope

The independent audit imports no new candidate modules. It reuses the prior
independent integer weight reconstruction, derives direction quotients through
an exact Gram expression, independently decodes all BF16/FP8 words and checks
every recorded source statistic and all 768 fine/coarse/error coordinates.
The receiving loss is checked both as a quadratic form and from the output
differences. All eight prescribed damage controls were rejected.

The five-member complete evidence archive occupies 39,792 bytes and retains
all 192 quotients and both complete source/output records. No model or package
was downloaded, and no numerical research ran locally. Host wall times were
3.91 s for production, 2.65 s for audit and 2.62 s for controls; peak RSS was
55,264, 48,412 and 47,984 KiB. These are verifier resources, not target timing.

Valid native input words do not establish that these deliberately constructed
sources occur at this particular normalized layer of a neural network. Nor
does decoded-real receiving loss establish native accumulation error, final
task quality or hardware energy. Full receiving products are ground truth
for this offline test, not part of a proposed online controller.

Retain this as evidence that useful observations can depend on residual
arrangement rather than only local magnitude. A next constructive proposal
must price how it acquires that information and demonstrate value against
global/weighted-source, direct-query and no-query controls. The example alone
does not establish a dissertation contribution or justify a mask/rank sweep.
