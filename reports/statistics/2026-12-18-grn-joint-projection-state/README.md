# Retained projection state at the ConvNeXt GRN join

This audit uses the archived ConvNeXt V2 Tiny stage-zero GRN activations
and their prepared W8 FC2 weights and offsets. The three
56 × 56 × 384 maps come from three blocks of one image. Global response
normalization forms one spatial norm per channel, then couples channels
through a common denominator. A matrix projection consumes the result.
This tests a different dependency from the pointwise temporal join in
the [Wan panel replay](../2026-12-18-wan-panel-batching).

## Exact state with a pending denominator

For a complete early channel panel, fix the represented gains
and matrix weights. The panel contributes \(Wx+rWDx\) to each
spatial position, where \(x\) is the source row, \(W\) is its FC2
weight panel, \(D\) is diagonal with the per-channel norms times
their learned gains, and \(r\) is the late common reciprocal.
Constants and the other panels are handled separately. Answers for
two distinct feasible reciprocals recover both \(Wx\) and \(WDx\).
In the ambient decoded-real linear model the minimum number of
retained coordinates is therefore the rank of the vertically stacked
matrices \(W\) and \(WD\). If positive norms of a whole panel are
already known, those norms constrain its values. For \(P\) spatial rows
and \(C\) fixed positive channel norms, the stack with per-row rank
\(R\) has at least \(PR-C\) independent tangent directions on the
product of spheres. This also lower-bounds the dimension of a
differentiable state recovering the two queries. These are coordinate
bounds and do not count arbitrary finite bit encodings.

The audit compares each binary32 norm to exact dyadic rounding
midpoints. It rounds the norm times gain to binary32 for \(D\).
The reference projection uses the decoded dyadic weights, its offset
and the represented gains in the affine expression above. Native
ordered GRN and FC2 arithmetic is outside this numerical model.

| Early channels | Rank of \(W\) | Rank of stacked map |
| ---: | ---: | ---: |
| 128 | 96 | 128 |
| 256 | 96 | 192 |
| 384 | 96 | 192 |

These ranks hold in all three blocks. A modular calculation certifies
a rational lower bound and meets the ambient upper bound in every
row. The last row is a control with a delayed reciprocal. If the
complete input has already supplied the reciprocal, the late-query
rank argument does not apply. Giving each of the three 128-channel
panels an independently variable reciprocal raises the rank to 384
in the separate four-projection control.

For a 256-channel beginning, retaining its ordinary projection
and the first 128 raw coordinates cannot recover the weighted
projection exactly. In that tested prefix of stored coordinates,
the unresolved subspace has ordinary rank 96 and stacked rank 128.
Keeping the first 160 raw coordinates leaves 96 unresolved and
the two ranks agree. This checks an indicated family of raw-anchor
choices with a linear decoder.

## Memory and error of finite states

Twelve selected spatial positions per block use the same reference
and realized reciprocal. All methods leave the suffix and offset
as in the shared reference. Numbers are relative RMS over the
twelve rows and 96 output columns, for the first 256 channels.

| Retained state | Compact bytes per row | Block 0 | Block 1 | Block 2 |
| --- | ---: | ---: | ---: | ---: |
| Raw BF16 source | 512 | reference | reference | reference |
| Two FP32 projections | 768 | 0.00000229% | 0.00000174% | 0.00000147% |
| Two BF16 projections | 384 | 0.151% | 0.113% | 0.079% |
| Two scaled INT8 projections | 192 | 1.107% | 0.846% | 1.185% |
| Scaled INT8 source | 256 | 2.124% | 1.003% | 1.100% |
| One BF16 projection with a mean coefficient | 192 | 22.013% | 24.830% | 22.210% |
| One decoded-real projection with a median coefficient | depends on encoding | 22.623% | 28.265% | 23.705% |

The byte column excludes alignment, scale headers, retained statistics
and other live state. Padding each projection to N128 makes the
two-projection FP32 and BF16 cases 1,024 B and 512 B per row. The
two-projection route requires either a second contraction or a
different way to realize the stacked state. Its byte counts do not
give the cost of generating it.

The one-projection route approximates \(WDx\) by scaling each output
of \(Wx\). Its mean coefficient minimizes expected squared error
under orthogonal channel columns, using weights \(W_{jc}^2 n_c^2\)
for output \(j\), with channel norm \(n_c\). The median minimizes the
worst-case per-output column norm with weights \(|W_{jc}|n_c\).
Both require a coefficient reduction per map and output, without
a second map-wide GEMM. They produce substantially larger errors in
this sample. The separate full-map ledger contains absolute squared
error upper bounds for the mean and median with an unrounded
projection. Those bounds use the realized reciprocal. An early
guard could use an upper bound from the accumulated nonnegative
norms, whose tightness has not been measured here.

## Evidence

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50162809670)
passes 100 synthetic controls and checks three learned blocks.
The [manifest](index.json) binds both successful logs and 19 frozen
source and input objects. The final replay agrees with the prior
successful run on shared fields. All reported errors are for the
declared surrogate and capture, with no device timing, energy or
task-quality measurements.
