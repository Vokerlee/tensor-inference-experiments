# Compact error statistics for hardware im2col, Winograd and GEMM

The [receiver replay](../2026-12-16-shift-radius-receivers)
fixes the operator inputs, output tolerances and rounding candidates.
Here the observer uses a short integer grid derived from the known
dyadic operand quantizer step, instead of forming centered statistics
on the full residual lattice. The exact-moment baseline keeps the
same proven shift radius. The two convolution modes use captured
SANA/LTX activation patches with matched synthetic filters and fixed
packet prefixes. The GEMM case uses archived ConvNeXtV2 fc2 weights
and 48 matched BF16 rows, with all seven nonempty K256 masks.

## What the observer stores

Let `s` be the original quantization step. The observer grid is
`g = s / 2^t`, limited below by the integer lattice. It describes
each original residual as `g z + ρ`, with integer `z` and
`|ρ| <= g/2`. Derive both `z` and the sign of `ρ` from the
quantizer's rounding increment and its magnitude remainder.
The numerical checks independently reconstruct them from the
original exact residual. This verifies the fused conversion
algebra on the represented operands.

Store the signed sum and square sum of the short `z` values
and the counts of positive and negative discarded terms. For
`n` lanes and a positive/negative count `P,N`, the maximum
centered remainder variance in units `(g/2)^2` is
`n(p + m) - (p - m)^2`, where
`p = min(P, N + floor(n/2))` and
`m = min(N, P + floor(n/2))`.
The maximum is attained at a corner of the sign-constrained
box. This needs only two sign counters in addition to the
compact moments. Compare the resulting centered Cauchy
interval with the direct signed-range interval, and use their
intersection. The compact-weight mode also rounds static
coefficient variance outward to at most 16 significand bits.

The comparison includes raw first and second moment interval
arithmetic as a control. That control uses independent bounds
for the two terms in `n Q - S²`. It can overestimate the
residual variance when those terms nearly cancel. The shift-square
mode uses an outward secant instead of squaring every lane.
With leading power of two `h`, the two pieces join at `3h/2`.
They inflate each unrounded lane square by at most 25/24.
The packet sum is still squared once. Nearly constant packets
can amplify the secant error in the centered subtraction.
Exactly constant short residuals can use zero compact variance.

## Captured decision results

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49882224206)
checks 256 convolution path cases and 672 learned GEMM masks. It
tests 85,920 receiver and tolerance decisions with 4-bit and 8-bit
activation codes. The row below aggregates all receivers and
tolerances. The signed-intersection version is only one possible
conservative certificate, so matching totals do not establish
equality of individual decisions.

| Observer | im2col admissions | Winograd admissions | Learned GEMM admissions | Total |
|---|---:|---:|---:|---:|
| Full residual moments | 15,474 | 4,452 | 1,201 | 21,127 |
| Independent raw moment intervals, `t = 4` | 14,353 | 4,061 | 1,117 | 19,531 |
| Signed intersection and 16-bit weight variance, `t = 4` | 14,761 | 4,182 | 1,071 | 20,014 |
| Signed intersection and 16-bit weight variance, `t = 8` | 15,450 | 4,437 | 1,201 | 21,088 |
| Shift squares and 16-bit weight variance, `t = 8` | 15,431 | 4,412 | 1,186 | 21,029 |
| Signed intersection and 16-bit weight variance, `t = 12` | 15,471 | 4,452 | 1,201 | 21,124 |

With `t = 8`, the observed maxima are 9 signed bits for a
normalized residual, 14 signed bits for its packet sum, 21
unsigned bits for its squared sum, and 29 unsigned bits for its
centered variance numerator. The secant variant has the same
maximum squared-sum and variance widths. The sign counts can
each use nine bits for K256 packets. At the coarser `t = 4`
grid, the signed intersection improves the aggregate convolution
admissions over independent moment intervals, while the
independent control admits more learned GEMM cases. The RMS
admission gap from the previous work remains.

Short arithmetic controls include 164 sign-count envelopes,
9,261 operand/weight pairs, 2,510 fused quantizer remainder
checks, 2,058 secant-square checks, and a constant-error case
for cancellation. The [archive index](index.json) binds the
frozen inputs and original logs. Earlier runs tested the short
moments first and then fused their input conversion with the
existing quantizer remainder.

The hosted replay computes all test oracles in exact Python
integers. It supplies the same output scale or exact RMS
reference energy to all modes. State widths cover normalized
integer residuals, not an implemented datapath. The experiment
does not price the quantizer alignment, state access, the
second shift interval, or the time or energy of exact fallback.
