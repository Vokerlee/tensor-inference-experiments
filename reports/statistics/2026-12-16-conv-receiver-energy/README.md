# Receiving-error bounds for two hardware convolution paths

The experiment reuses the [captured activation slices and native packet plans](../2026-12-16-conv-budgeted-issues/README.md)
from the earlier im2col and Winograd comparison. Each case has a
4×4 source tile, a dense 3×3 valid convolution, 256 input channels
and four active output channels of the modeled N128 panel. The
filters are the same deterministic positive and signed controls.
The two lowered paths reproduce the same four spatial positions
with exact arithmetic before activation rounding. Their native
rounding points are individually packed im2col windows and the
16 Winograd coordinates produced by F(2,3) input preparation.
The third control rounds each source position once and fans the
same perturbation out through all relevant im2col copies. The
auditor independently pulls the exact Winograd path back to each
raw source position and verifies equality of coefficient rows.

## What the receiving contract observes

For a fixed receiver direction, the exact worst error under one
Euclidean energy cap per independent packet is the sum of the
packet radii times the norms of their receiving coefficient rows.
For a source position that is reused, the coefficient rows from
all routes are added before taking the norm. This preserves
cancellation through the horizontal contrast of adjacent spatial
outputs. For the individual convolution outputs, each source
position appears at most once in a given window, which gives
equal scalar bounds for shared and independent copies.

The reported scopes are the spatial output, ordinary ReLU, a
shifted ReLU whose bias places one site per channel at threshold,
and the linear horizontal contrast. The nonlinear comparisons
provide exact reference preactivations as receiver context.
Their infinity-norm extrema follow by evaluating the positive
endpoint of each scalar error interval. Integer square-root
brackets enclose the exact-radius comparisons in the common
dyadic output lattice. Euclidean upper bounds use the coordinate
box, a pooled exact-power Gram estimate, and the known output
geometry where available.

Native im2col separates four independent spatial output sites.
Winograd's inverse directions form four groups of pairwise
orthogonal spatial vectors. The compiler bounds the squared
error inside each group by adding its plane bounds, then uses
the sum of group radii across groups. These bounds describe
numbers propagated through the numerical model. They do not
measure feeder throughput, vector hardware cost or energy.

## Results

The audit compares 128 pairs of native paths and their shared-source
controls, totaling 9,088 prefixes including empty selections. At
each precision and each receiver there are 64 cases. “Full” means
narrowing every packet of the stated mode. Tolerances are fractions
of the same pre-bias reference amplitude.

| Receiver, 8-bit and tolerance | im2col guaranteed / realized | Winograd guaranteed / realized |
| --- | ---: | ---: |
| Ordinary ReLU, 1 / 32 | 21 / 59 | 10 / 61 |
| Ordinary ReLU, 1 / 64 | 14 / 49 | 10 / 50 |
| Horizontal contrast, 1 / 32 | 0 / 50 | 0 / 61 |
| Horizontal contrast, 1 / 64 | 0 / 31 | 0 / 50 |

For the same full 8-bit common-source quantization, preserving
the copies' equality gives a strictly smaller contrast bound
in all 64 cases. At tolerance 1 / 32 it guarantees six cases
against zero under independent copy bounds, with the same 50
realized passes. At 1 / 64 neither bound certifies the full
selection. Across nonempty shared prefixes the contrast bound
improves in 792 of 1,024 8-bit cases and 816 of 1,024 4-bit
cases. All coordinate bounds before the contrast stay equal
for the two sharing models. Full 4-bit selections are not
certified in any tested path or receiver at either tolerance.

For the Euclidean comparison, the separated error bound improves
on the pooled power bound at 1,838 of 2,304 nonempty native 8-bit
im2col prefixes and 656 of 1,024 Winograd prefixes. These counts
compare the two spectral candidates before intersection with the
coordinate box. With a normalized ordinary ReLU budget of 1 / 64,
the certified Euclidean prefixes sum to 1,094 im2col and 472
Winograd narrowed blocks across their respective 64 cases.
There are 36 possible narrow blocks per direct tile and 16 per
Winograd tile, so sums of prefixes are not throughput measures.

Under the earlier conditional issue model, one K256 narrow issue
replaces two K128 wide issues. Using the certified ordinary ReLU
infinity-norm prefixes at 1 / 64 gives 3,625 im2col and 1,682
Winograd matrix issues across the 64 cases, before operand
preparation, bank service, partial storage and inverse work.
With the two paths compared at an identical output contract,
changing the receiving vector operation can change which
narrow choices are legal even though the convolution is unchanged.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49802950554)
checks common-source pullback coefficients, reconstructs all
native and shared prefixes, checks the Euclidean bounds and
verifies the square-root enclosures. No relevant infinity-norm
prefix decision depends on an unresolved rounding bracket.
The [archive index](index.json) binds all numerical inputs and
the corresponding implementation. No neural task accuracy or
physical accelerator timing or energy was measured.
