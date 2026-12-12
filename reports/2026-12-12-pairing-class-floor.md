# A packet-local pair-class limit, with an enclosed RNE reference

In **881 of 1,056 saved source-row/precision cases**, every permitted pairing
has strictly larger expected squared output error than nearest rounding.
The comparison uses exact integer/Fraction bounds and an enclosed reference;
it does not treat an observed FP64 norm as exact. The remaining 175 cases are
unresolved by this bound, not examples of successful coupling.

The class allows any disjoint matching within each logical K256 packet,
including matching selected from the current input before the pair coins.
It preserves the same P256 scalar rounding marginals and independent coins
between pairs. [CoSR Appendix C.2](https://arxiv.org/html/2612.10972v1) already
covers arbitrary preselected pairings; the present diagnostic limits that
control class rather than proposing a new pairing algorithm. Matching and
wiring costs are optimistically zero. Cross-pair
dependence, larger shared-randomness blocks, cross-packet pairs and changed
scalar marginals are outside this result.

## Executed evidence

[Run 48921506116](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48921506116)
passed five tests and complete independent replay at
`1c0b86025b75e4535d1d0c4a0c3f2f3907943e8b`. There were no failed attempts.
The auditor imports none of the new producer, floor or reference-envelope
implementation. It checks all 4,724,352 ordered column comparisons, maximizing
partners, minimal Q256 ceilings, exact scalar bounds and complete aggregates.
It replays the ordered FP64 reference through bounded prefix-sum chunks and
computes squared norms through aligned integer ratios instead of the producer's
Fraction square summation. No comparison tolerance decides the exclusions.

The unchanged eight source groups comprise two ConvNeXt groups with
M=128, K=768, N=192 and six SANA groups with M=16, K=2880, N=1152.
All three previous precisions, 4/6/8 bits, are retained. The complete output
domains, BF16 sources, native A8 candidate identities and fixed W8 baseline
are unchanged. The SANA final logical packet has 64 values. This is not a
whole-network task benchmark or the older 20-panel/three-family population.

## What is bounded

For a fixed receiving matrix W, let d_i be the squared norm of column i.
For every other column j in the same packet, bound its absolute normalized
correlation with column i by an upward Q256 value kappa_i. For the prescribed
scalar variance v_i, define

    L = sum_i (1 - kappa_i) d_i v_i.

Covariance Cauchy–Schwarz and the arithmetic–geometric mean inequality bound
the possible benefit of each pair by its two column contributions. Summing
over disjoint pairs proves that expected squared receiving error is at least
L for **every** permitted matching. The common finite bias contributes a
nonnegative term and is dropped conservatively, not assumed zero. Unpaired
coordinates only loosen this lower bound.

The integer W8 packet Gram supplies exact column energies and correlations;
its common weight step cancels in normalized correlations. Positive packet
floor sums fit the declared 55-bit range and are converted to exact dyadic
Fractions. The independent replayer uses per-coordinate rational terms.
These are classical inequalities and supporting diagnostics, not a new
general probability theorem or a proposed runtime observer.

## The reference is enclosed too

The RNE residual is verified to be an exact finite BF16 subtraction under the
zero-code/Sterbenz conditions. An explicit FP64 multiply followed by ordered
addition over K computes the offline error product; it uses no BLAS or reduced
operand precision. BF16 operands put nonzero products/sums above the FP64
subnormal range and keep absolute sums below its overflow range at these widths.

Under the standard relative-rounding model in
[Higham’s ASNA02 lecture](https://www.maths.manchester.ac.uk/~higham/talks/asna02.pdf),
with declared IEEE round-to-nearest arithmetic, u=2^-53 and
gamma=2Ku/(1-2Ku) conservatively bound the dot-product error. Exact rational
squared source/weight norms give a squared Frobenius allowance rho2. If a2 is
the exact squared norm of the **observed** FP64 error output, fixed epsilon=2^-20
and Cauchy give

    actual real RNE squared error <= U
    U = (1 + epsilon) a2 + (1 + 1/epsilon) rho2.

Only the exact comparison L>U excludes a row. The displayed decimal ratios
below are summaries, not inputs to that decision. The earlier FP64 RNE norms
are retained as numerical consistency controls only.

This reference contract concerns the exact-real fixed-W8 linear operation.
It certifies neither a custom accelerator's arithmetic nor a native finite
inference path. CPU execution duration is not target-chip duration or energy.

## Complete counts and aggregate bounds

| Family | Bits | Rows excluding every permitted pairing | Sum L / sum U | Mandatory pair-law aggregate excluded |
|---|---:|---:|---:|---|
| ConvNeXt | 4 | 218/256 | 1.25954 | yes |
| ConvNeXt | 6 | 212/256 | 1.12718 | yes |
| ConvNeXt | 8 | 219/256 | 1.12694 | yes |
| SANA | 4 | 82/96 | 1.29718 | yes |
| SANA | 6 | 78/96 | 1.13165 | yes |
| SANA | 8 | 72/96 | 0.99258 | unresolved |

An aggregate exclusion concerns using a law with the prescribed SR marginals
on **all** those rows, even with arbitrary row-dependent matching. It is not
an exclusion of a hybrid that retains deterministic RNE on some rows. Such a
hybrid changes the available action class and requires its own bound. The
unresolved SANA8 aggregate does not establish that a better matching exists.

The all-column maximum correlation ceilings are 210/256 for ConvNeXt and
167/256, 186/256, 213/256 for SANA blocks 0,14,27. Per-column bounds, rather
than this single worst value, produce the result. A negative fixed-adjacent
experiment alone could not have established the same control-class limit.
This does not show that quantization, dependent rounding in general or the
training use of stochastic rounding fails.

## Resources, retained evidence and decision

The bounded hosted producer used 19.22s elapsed / 224,304KiB peak RSS; independent
replay used 20.89s / 277,036KiB. Four unchanged pinned weight intervals totaling
20,496,384 payload bytes were fetched only into that runner's transient cache.
No new model, source capture, random bank or local numerical execution was added.
All full Grams and receiving products are offline research work. There is no
extra receiving GEMM in a proposed runtime algorithm.

Park attempts to repair the excluded cases by changing only packet-local
pair assignments or within-pair joint tables. Keep the 175 unresolved cases
and the mixed RNE/pair-policy question visible. Stronger conclusions would
need a stronger bound or a different computation/error class; another matching
sweep is not evidence that the present lower bound is sharp.

[Complete evidence](statistics/2026-12-12-pairing-class-floor/) includes every
per-column ceiling/witness, exact floor words, reference output, rational norm
and lower/upper bound, exclusion, report, audit and reconstructible log.
Capsule: 2,502,722 bytes, SHA-256
`6cc00fcb1d088c49e9585bc224bd15cb3f3233de50beb307252b7a30ac36c7da`.
Report SHA-256:
`8c880599da3c39a6905835c459ef93062cd8f25ea2e9da0eaa513d646916ab4e`.
