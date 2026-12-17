# What an activation error observer must measure

The experiment compares information available to an admission policy for
INT8 and INT4 activations. It replays fixed W8 GEMM rows, spatial SANA
convolution fragments and complete Wan temporal output panels. Convolutions
use paired implicit im2col and Winograd routes on matching source regions and
the same spatial or temporal outputs. The compared cuts include the
matrix output, ReLU, spatial differences and temporal differences. This
study isolates activation encoding. The Winograd activation-only control
uses the exact transformed coefficients. Native representation of those
coefficients, finite accumulator rounding, full layer accuracy and model
quality are outside this control.

## What the observer learns

Let \(A\) map an activation error \(\delta\) to error at a linear receiving
cut, and let \(P\) have orthonormal rows. The observer sees
\(z=P\delta\) and \(\|\delta\|^2\). The unseen component has squared norm
at most \(\|\delta\|^2-\|z\|^2\). For the first \(q\) right singular vectors
of \(A\), the maximum squared receiving error over that conditional ball is

\[
\sum_{i=1}^{q}\sigma_i^2 z_i^2
+\sigma_{q+1}^2\bigl(\|\delta\|^2-\|z\|^2\bigr).
\]

The visible and hidden output components are orthogonal for these
projections. The formula delineates the value of the ideal leading
singular coordinates. An arbitrary signed block partition uses a
different geometry. Each statistic sums the input error with a static
sign per input coordinate. This cheaper statistic needs one pass over the
coordinates. The remaining uncertainty is the contraction onto the
orthogonal complement of those signed block directions. The audit
compares a triangle bound with a finite trust-region dual bound for
these group observations. An additional comparator uses only squared
error per encoding packet, with one precomputed quadratic envelope per
packet.

An observed candidate provides a causal output-dependent denominator
through the triangle inequality. If its norm is \(Y\) and the desired
relative RMS is \(1/k\), any absolute error bound at most \(Y/(k+1)\)
is sufficient. The pre-issue linear test instead estimates a lower
reference norm from the same projections applied to the original
input, and charges for those extra projections. After ReLU the
numerical spectral diagnostic uses the global Lipschitz bound.

The independent integer control uses the archived dyadic
coefficients and preserves the full bias. It bounds unobserved
error with a static safe Gram ceiling, then encloses the output
reference lane by lane with outward integer radii. Those intervals
can also be passed through ReLU and used with the
[joint endpoint score](../2026-12-17-observed-receiver-box).
The integer certificates apply to the decoded contraction and its
declared receiver, with a separate exact observed reference check.
They do not certify GPU or accelerator FP32 rounding. The spectral,
trust-region and packet comparisons use binary64 diagnostics. They
are useful for comparing information budgets; their floating-point
enclosures are not certified.

## Matched results

The table gives counts for the declared activation-only A8 control.
Packet-energy results are observed-output binary64 decisions, using
the common relative RMS rule.

| Receiving cut and route | Relative RMS tolerance | Realized pass | Packet-energy pass |
| --- | ---: | ---: | ---: |
| Fixed-W8 GEMM, linear | 1/64 | 48/48 | 0/48 |
| Fixed-W8 GEMM, ReLU | 1/64 | 48/48 | 0/48 |
| Wan temporal contrast, im2col | 1/16 | 2/6 | 0/6 |
| Wan temporal contrast, Winograd | 1/16 | 4/6 | 0/6 |
| SANA horizontal contrast, im2col | 1/16 | 44/48 | 2/48 |
| SANA horizontal contrast, Winograd | 1/16 | 46/48 | 12/48 |
| SANA horizontal contrast, im2col | 1/64 | 26/48 | 0/48 |
| SANA horizontal contrast, Winograd | 1/64 | 36/48 | 1/48 |

At 1/64 the GEMM rows first pass the leading-singular-direction test at
1 to 98 directions, with a median of 33. At rank 16 the test admits 6 of
48, and at rank 64 it admits 39 with the returned output or 38 with the
pre-issue reference bound. Four signed block sums admit one row in the
floating-point comparison, and 32 admit three. The exact signed
integer tests, through 32 groups, admit none. After ReLU, the spectral
diagnostic with rank 128 admits 45 of 48 under its global Lipschitz
bound. The integer interval and joint score add no admissions at
1/64 in these tested GEMM and Wan cases.

At the looser 1/16 tolerance, the exact norm-only observer admits all
48 GEMM linear outputs after issue. At the ReLU cut, it admits 33,
or 34 using four signed blocks. The corresponding numerical GEMM
linear projection charges K128 wide issues, K256 narrow issues,
and a vector statistic and check. At 2,048 modeled scalar
operations per tick, the 48 observed-output norm decisions cost
192 serial ticks versus 288 wide-only ticks. This pricing describes
the numerical comparison. Full integer word widths and critical
paths required for the exact check have no hardware price here.

For Wan, all six A8 outputs that fit at 1/16 across the two
lowerings require the complete leading-coordinate basis in this
test. The other cases fail the target in the realized outputs.
The numerical observer prices a failed late check with both the
narrow attempt and wide retry. For SANA each available output is a
sparse saved fragment, so the numerical comparison attaches no
native N128 scheduling cost. Independent results on full learned
regions handle [bank occupancy, prepared weights and inverse
placement at the actual RMSNorm cut](../2026-12-17-ltx-banked-lowering-schedule)
and [operand delivery under a faster array clock](../2026-12-17-window-read-retention).
The thresholds above constrain candidate accuracy at the named
receiver. They do not determine whole-device time or energy.

## Evidence

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50013208387)
checks 1,504 directional controls, 373 integer controls, and 592
learned representation and format cases. The three successful
runs agree on shared discrete decisions and integer fields.
Binary64 values are compared with tolerance, excluding diagnostic
ratios to very small realized errors. The four failed attempts
identified a missing runner utility, an invalid slice, and a
binary64 range assumption for stored bias. The [manifest](index.json)
binds all seven attempts, the final result capsule, and 72 frozen
source or input blobs.
