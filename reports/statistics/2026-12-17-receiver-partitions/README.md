# Position-sensitive residual sums for quantized matrix outputs

The replay compares three ways of placing a fixed number of
signed residual sums over the same quantized operands. It uses
48 fixed-W8 GEMM rows, six paired Wan temporal contrasts, and
48 paired SANA fragments for both implicit im2col and Winograd.
SANA is evaluated at its local spatial output and a diagnostic
horizontal difference. The SANA archives retain partial
channels and do not give native array occupancy. Winograd's
exact transformed coefficients isolate activation encoding;
native accumulator and subsequent graph rounding require
separate enclosures.

## What changes at the encoder

Each lane contributes its squared residual to one shared energy
and its signed residual to one assigned group accumulator.
The roots are the physical encoding packets of up to 256
values. Extra group sums subdivide those roots. The original
activation codes, stride, and GEMM geometry are fixed across
the layouts.

The contiguous layout splits adjacent lanes. The spectral
layout sorts the static receiving columns by their projection
on the leading direction of the current group's centered
Gram. The bank-balanced layout uses the same direction with
left/right quotas within each declared 32-lane source window.
Both allocate the next split where it removes the most
remaining column variation in the static selection model.
For a split into \(m_0,m_1\) columns with means \(\mu_0,\mu_1\),
the decrease of the hidden receiving Gram is
\[
\frac{m_0m_1}{m_0+m_1}(\mu_0-\mu_1)(\mu_0-\mu_1)^{\mathsf T}.
\]
The resulting trace and spectral differences quantify the effect
of a choice of statistic on the receiving output uncertainty.

The certificate uses a small static quadratic over the group
sums and the pooled remaining residual energy. Integer
verification encloses the proposed static inverse solve.
Rounding the static matrix to 16-bit coefficients and covering
its row rounding residuals gives a safe quadratic majorant.
The live computation is a group reduction and a quadratic
score, with a receiving norm test. The result also records a
binary64 oracle for the same ellipsoid. It maximizes the exact
relative-risk quadratic \(k^2\|e\|^2-\|y-e\|^2\), with error
\(e\) and observed candidate \(y\). This distinguishes a loose
certificate from a bound on what those observations can
certify under the ellipsoid abstraction.

## Same codes, positional information and actual decisions

The following A8 counts use up to 24 extra groups over the
physical-packet observer. The full ellipsoid uses the same group
sums and residual norm as the compact guard. “Packed” uses the
16-bit static coefficients and an exact integer acceptance
test on the decoded arithmetic.

| Fixture and receiving cut | RMS tolerance | Layout | Actual pass | Packed | Full ellipsoid |
| --- | ---: | --- | ---: | ---: | ---: |
| Fixed-W8 GEMM | 1/64 | Physical packet sums only | 48/48 | 1/48 | 1/48 |
| Fixed-W8 GEMM | 1/64 | 24 contiguous splits | 48/48 | 1/48 | 3/48 |
| Fixed-W8 GEMM | 1/64 | 24 spectral splits | 48/48 | 5/48 | 5/48 |
| Fixed-W8 GEMM | 1/64 | 24 bank-balanced splits | 48/48 | 5/48 | 5/48 |
| Wan implicit im2col temporal contrast | 1/16 | 24 spectral splits | 2/6 | 0/6 | 0/6 |
| Wan Winograd temporal contrast | 1/16 | 24 spectral splits | 4/6 | 0/6 | 0/6 |
| SANA implicit im2col local output | 1/64 | 24 spectral splits | 40/48 | 10/48 | 25/48 |
| SANA Winograd local output | 1/64 | 24 spectral splits | 38/48 | 12/48 | 22/48 |
| SANA implicit im2col horizontal difference | 1/64 | 24 spectral splits | 26/48 | 4/48 | 7/48 |
| SANA Winograd horizontal difference | 1/64 | 24 spectral splits | 36/48 | 6/48 | 8/48 |

For SANA Winograd at 1/32 after the horizontal difference,
the packed guard certifies 14 of 48 whether the layout is
compiled for the local output or recomputed for the difference.
The full ellipsoid oracle admits 20 with the reused layout and
23 with the specialized layout. For GEMM at 1/64 the remaining
43 rows under the spectral and bank-balanced layouts have an
adverse direction in the ellipsoid. A tighter evaluation of
that ellipsoid cannot admit those rows. This last result is
about the conditional ball of residuals: encoded cells narrow
the set of inputs allowed in the actual computation.

To check the narrower set, the experiment tests alternative
integer inputs that preserve the narrow codes, stride, energy,
and every signed group sum. Four extra groups distinguish all
15 previously recorded strong GEMM pairs for every tested
layout. This is separation of a known set of examples.
With a new exact-cell search at 1/64, up to 24 extra groups
still allow a conflicting alternative on 15 of 48 original
passing rows for contiguous routing, compared with three of
48 for spectral and bank-balanced routing. The search uses
the relative-risk gradient to propose candidate permutations
and exact decoded reference arithmetic to verify them. It
establishes those collisions, without counting all possible
alternatives.

## Resource consequences

For GEMM, one physical-packet sum per packet yields a peak
of 32 terms for one group over a 32-lane window. With 27
sums, this remains 32 for contiguous routing, is eight for
spectral routing, and is four for bank-balanced routing. The
latter two need 1,236 bytes of static assignment and score
metadata in the model; the baseline uses 112 bytes. These
fan-in counts precede actual bank arbitration, reduction tree
layout, and vector shuffle scheduling.

The serial service grid charges source operations, the
vector norm and quadratic guard, issued narrow work, and
wide retries. At 2,048 scalar slots per tick the GEMM A8
bank-balanced case at 1/32 takes 336 modeled ticks across 48
rows. Always-wide costs 288. The narrow issues, wide retry
issues and post-checking account for 240 ticks. A serial
speedup therefore requires fewer than 48 additional charged
source ticks across the 48 rows in this scenario. At 1/64
the same layout takes 546 ticks. Neither these prices nor
the fan-in counts measure real accelerator energy.

## Evidence

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50024162585)
checks 36,870 controls, 199 learned geometries, 5,616
layout/format rows and 22,464 relative-risk oracle decisions.
The [manifest](index.json) binds all four hosted attempts and
87 source and data identities. The successful runs agree
exactly on their overlapping integer bounds and admissions.
The third attempt exposed a numerical trust-region boundary
cancellation; the final run uses shifted distances from the
largest eigenvalue and checks both dual values and feasible
witnesses. The [previous packet archive](../2026-12-17-packet-residual-envelope)
binds the older same-code examples that this replay rechecks.
