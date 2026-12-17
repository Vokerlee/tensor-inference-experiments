# Early LayerNorm projection with a late mean correction

The [GRN retention replay](../2026-12-18-grn-retention-service)
needed two dynamic head projections to defer its shared scale.
For per-row LayerNorm followed by a fixed linear map, one
projection is sufficient in decoded-real arithmetic. Using a
prepared matrix \(M\), an early input anchor \(a\), and the
prepared row sums \(c=M\mathbf 1\), the centered output is
\(s[M(x-a\mathbf 1)-(\mu-a)c]\). Here \(\mu\) is the mean and
\(s\) is the represented inverse standard deviation. The
projection uses the original contraction shape and the correction
is a vector operation. Static affine gains may be folded into
the prepared matrix under a matched real-valued contract. The
replay uses a unit gain and omits the static output offset.

The data contain 36 captured BF16 ConvNeXt rows with prepared
W8 projection weights, used as operands of an **imposed**
LayerNorm. The native ConvNeXt operation at that boundary is GRN.
The controls include 27 translated or untranslated narrow-spread
rows, nine off-grid shifted rows, and two earlier constructed
normalization inputs with another retained W8 matrix. These
cohorts exercise the algebra and rounding. They do not imply
that these distributions occurred before a trained LayerNorm.

## Comparisons and numerical contracts

- **Late projection.** Normalize using the common exact mean
  and represented reciprocal, quantize the normalized vector,
  and project.
- **Early projection.** Quantize the shifted input, project
  once, and apply the late correction. Compare \(a=0\),
  the first input, the midpoint of the first 16 inputs, and
  the actual mean as a late-only control. The early input
  shift is decoded-real in the main quantization comparison.
- **Anchor choices.** Select the available anchor with the
  smallest input peak or the smallest input quantization
  squared error. The second choice needs candidate scans
  but only the selected matrix projection. The audit evaluates
  the receiving outputs of each choice for comparison.
- **Rounded statistics and accumulation.** Separately use
  FP32 one-pass moments in anchored coordinates and ordered
  K128 BF16 or K256 FP8 accumulation on the first eight
  outputs of selected rows. Both use a rounded vector
  correction. The main relative certificate covers a
  decoded-real correction and one binary32 rounding per
  matrix output. It does not cover the separately replayed
  ordered matrix, mean, scale or correction errors.

The relative certificate can test a retained vector with
neither mean nor scale available. The minimum centered
reference norm over all mean corrections is its distance
from the span of \(c\), reduced by a bound on projection error.
Positive common gain cancels in the relative metric. A
prepared Gram spectral upper bound charges the input
quantization residual, and binary32 output cells charge
the port error. The replay verifies every admitted case
against the exact decoded-real receiving error.

## Results

Figures below are median relative output norms, expressed
as percentages. The observed denominator is common to
all methods in this comparison. The error under a separately
rounded correction and the ordered subset are in the archive.

| Cohort / format | Normalize first | Early without shift | Early, first-16 midpoint | Early, minimum input-error anchor |
| --- | ---: | ---: | ---: | ---: |
| Captured BF16 operands, BF16 | 0.1425% | 0.000002% | 0.2347% | 0.000002% |
| Captured BF16 operands, FP8 | 2.3798% | 2.1751% | 3.4492% | 2.1121% |
| Constructed shift 128, FP8 | 4.1750% | 100.0211% | 0.000002% | 0.000002% |
| Constructed shift 128 off-grid, FP8 | 3.1192% | 100.0038% | 2.9104% | 2.9104% |

Unshifted BF16 preserves the captured operands exactly at
the input boundary. The inexpensive mean-independent test
certifies all 36 captured rows at relative \(1/128\).
In the sampled ordered subset, the largest unshifted
BF16 error is 0.000026%. A forced midpoint introduces
rounding that was absent in the original BF16 representation.
Selecting by the smallest input peak chooses the midpoint
on 32 of 36 captured rows and raises the BF16 median
error. Selecting by source error keeps the original
representation on all 36.

For FP8 with captured operands, the minimum-input-error
anchor passes the exact receiving budget \(1/32\) on
35 of 36 rows. The conservative projector/spectral
certificate admits none, even with the actual mean.
The one-contraction identity is therefore stronger here
than the tested inexpensive FP8 admissibility rule.

The tiny errors on one constructed shifted family occur
because anchoring places its residuals on the FP8 grid.
The off-grid control makes this dependency visible:
the midpoint helps but passes \(1/32\) on only five of
nine rows with ideal correction. In the FP32 moment
control, unshifted variance is negative on three of
those nine rows, while both early anchors yield valid
variances on every row. The three shifted copies in
the grid-aligned family also agree in all 72 anchored
translation checks, including the fields with ordered
arithmetic where present.

## Scope and evidence

For one N128 FP32 output panel, retaining an early
projection takes 512 B before mean correction. A
K384 BF16 input row uses 768 B and takes three
K128 issues, while a K192 BF16 input uses 384 B
and takes two. The early algebra does not change
the issue count and its memory comparison reverses
between these input shapes. It still needs space for
incoming operands, reduction state and the correction.
No lifetime or device-energy advantage follows from
these point sizes alone.

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50175021122)
exercises 74 rows, 84 affine controls and 72
translation controls. The 65 overlapping rows agree
with the earlier successful execution. The initial
attempt exposed a non-dyadic exact mean in an integer
lattice helper. The corrected replay uses a rational
mean correction and direct BF16 rounding of rationals.
The [manifest](index.json) binds the three logs and 26
frozen source and input objects.
