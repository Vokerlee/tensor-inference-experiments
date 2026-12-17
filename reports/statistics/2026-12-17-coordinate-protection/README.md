# Coordinate protection and the information available at vector receivers

This study compares selective exact output replacement before a signed
linear receiver and a native normalization. It distinguishes the
actual repaired output, the bound available from protected coordinates,
and the tighter bound when the repaired narrow candidate already
exists. The tests use fixed decoded maps and frozen captures.

## Signed GEMM and cancellation

The [ConvNeXt V2 paired projection](../2026-12-17-protected-cohort-schedule)
has 48 captured pairs for y0 + t y1. Packing changes only the
second row's final source block. An exact replacement of selected
output coordinates excludes those coordinates from the residual
error. The selected exact output also gives a lower bound on
the reference norm downstream. The experiment selects lanes either
by the full weight-row energy or by greedy reduction of a certified
row-sum bound on the remaining weight Gram. It uses weights alone
to choose these orders.

At relative RMS 1/64 over the entire negative interval [-1, 0],
38 of 48 uncorrected cases pass in exact arithmetic. Protecting 16
coordinates changes that to 42 for either selection method. The
weight-energy order verifies 11 with the observed reference
coordinates and the true repaired error energy. With the full
reference norm but the source-side error cap, it verifies five.
The live combination of projected reference and source-side cap
verifies zero. Both pieces of information are limiting. With one
observed coordinate its reference floor vanishes somewhere in the
interval in 27 cases. Two observed coordinates remove these exact
zeros in all tested pairs and still give zero full-interval admissions.

A signed magnitude hint narrows the domain. For a fixed sign s, the
largest admissible constant error is the minimum of the reference
floor divided by t squared over the admitted interval, scaled by the
squared tolerance. Substituting z = 1/|t| reduces the calculation to
a convex quadratic over a half-line. At 1/64, the 16 weight-energy
coordinates certify [-1/2, 0] in 35 pairs before replacement and
45 after it. For [-3/4, 0] the counts are five and seven. These
are interval guarantees and carry no distribution assumption about
the runtime coefficient. Computing the repaired lanes and delivering
the hint before commitment would be separate service requirements.

## Native LTX RMSNorm

The [banked LTX capture](../2026-12-17-ltx-banked-lowering-schedule)
binds 105 native conv1 regions with 32 positions per region. The
study uses matched learned filters and archived INT8 implicit im2col
and spatial Winograd outputs. Selected coordinates are replaced with
the common FP64 spatial reference as an ideal repair. The
narrow-magnitude rule chooses lanes using only the computed narrow
output. Its lookup of exact replacement values represents a
diagnostic way to price which lanes would need to be rerun.

For a fixed tolerance and known per-coordinate reference and error
energies, the protected-subspace chord guarantee becomes an additive
covering threshold. The exact smallest cardinality uses the largest
coordinate contributions. For a fixed cardinality, minimizing the
chord gives a one-dimensional fractional objective. Repeatedly
choosing the largest weights at a trial ratio and updating the ratio
gives its optimum. A discrete budget allocation across positions
then minimizes the pooled bound when each site can choose its own
coordinates.

At absolute RMS 1/128 with four repairs per position, the
protected-coordinate bound certifies 2 of 105 regions for either
lowering with the first four lanes. Narrow-magnitude selection gives
92 im2col and 21 Winograd regions. With an oracle selecting lanes and
the same budget of 128 repairs per region, allowing zero to eight
per position instead of four everywhere moves the pooled counts from
93 to 95 and from 24 to 25, respectively. All these certificate
comparisons use the actual error radius as a supplied input. Lane
selection has a larger effect here than allocation across positions.

An exact-coordinate replacement reduces the pre-normalization
squared error. At the normalized output, correcting one lane chosen
by narrow magnitude increases the observed error at 1,361 of 3,360
im2col positions and 1,276 of 3,360 Winograd positions. A two-channel
control reproduces the effect when a radial error becomes directional
under the replacement.

## What changes when the candidate norm is available

The repaired narrow candidate fixes the shared-coordinate energy A
including the epsilon term and its own unprotected energy Z.
The largest augmented angle at a supplied tail-error radius can
be evaluated by the tangent to the error ball, or by the radial
point when the tangent would leave the free tail subspace. This
conditional bound uses more information than the protected
coordinates alone. The visible normalized error is bounded by the
augmented chord. A downstream observer can reuse the candidate norm
already computed by RMSNorm.

At absolute RMS 1/128, using the candidate norm with no repair
certifies 102 im2col and 82 Winograd regions, against 102 and 85
actual passes. With error energy inflated by a factor of two, the
certificate counts are 77 and 26. The same candidate observation
at 1/256 certifies 25 im2col and 14 Winograd regions at the oracle
energy. It uses the actual error energy input rather than a source
certificate. Candidate observation is a later graph cut than the
decision to run the original convolution at low precision.

The [Wan source-side audit](../2026-12-17-protected-output-anchors)
gives a separate test of a deployable error input. The new replay
keeps the same 96 input, encoding and protected-order cases
with both hardware lowerings. Across the five tested tolerances,
the late chord bound verifies 95 of the 96 passing instance/tolerance
pairs using their exact error energies, versus 72 with the previous
protected-only bound. Substituting the causal spectral source cap
still verifies zero with either bound. The available denominator
information nearly resolves the oracle comparison. The error
enclosure for these maps remains the operative limit.

## Reproduction

The [paired GEMM and LTX audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50112690130)
checks 4,453 controls, including small exhaustive coordinate budgets,
signed interval tests and candidate-conditioned tangency witnesses.
It preserves 210 learned convolution path/region records. The
[matched Wan audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50113182740)
preserves the original reference results. The [archive index](index.json)
binds both experiments and their frozen source objects. The study
measures numerical bounds and diagnostic repair work. It does not
include the actual cost of exact lane recomputation, retaining raw
inputs through a late fallback, on-chip scheduling or energy.
