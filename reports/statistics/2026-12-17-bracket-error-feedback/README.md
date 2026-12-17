# Feedback rounding within the original activation codebook

This experiment uses captured fixed-weight GEMM and matched Wan
decoder convolution operands from the earlier
[coordinate and normalized receiver campaign](../2026-12-17-coordinate-protection).
The GEMM endpoint is the linear result with relative RMS error.
The convolution endpoint is the diagnostic temporal contrast
followed by channelwise RMSNorm with absolute RMS error. Implicit
im2col and temporal Winograd keep their separate prepared forms.
For each convolution pair, one native output panel is exact and
the other uses the candidate encoding.

Every encoding keeps the original power-of-two packet scales and
the same INT8, INT4, E4M3FN or E2M1 alphabet. The original source
value may have a singleton code or adjacent allowed endpoints.
The encoder keeps one signed residual carry for each spacing
between adjacent endpoints within a path. Paths stay within the
original packet and reset after at most eight or 32 lanes.
A fixed weight-selected ordering and sign pattern changes the
rounding decisions while keeping the result in original lane
order. Shared paths use both receiving panels' weights to choose
one ordering that can serve either protected-panel choice.

## Error and boundary terms

For each signed path, the raw residual is the difference of its
prefix states. Summation by parts therefore yields an interior
product by differences of successive signed weight columns and
a terminal product by the last signed column of each path.
The weight-difference and terminal maps are fixed for every
codebook gap assignment. Two compiled spectral caps and the
observed energies of the two states give a receiving error
enclosure. Ordinary source residual energy under the original
weight map gives a separate enclosure.

A second version encodes the one terminal residual per path in an
INT8 correction packet and subtracts its receiving contribution.
Its boundary error is now governed by the INT8 representation
error of the terminal scalars. The interior stays unchanged.
The reduced boundary enclosure can coexist with higher actual
error when the original boundary contribution canceled part of
the interior contribution.

The summation-by-parts identity follows the classical
[sigma-delta frame variation analysis](https://doi.org/10.1109/TIT.2006.872849).
[Frame Quantization of Neural Networks](https://doi.org/10.1007/s00041-025-10182-7)
studies prepared weight-frame expansions. The present comparison
uses fixed matrix weights and native runtime activation brackets.

## Weight geometry predicts the direction of the INT8 comparison

Under independent uniform fractional parts on a common grid, the
modular carry states are independent and uniform. Their variance
equals the per-coordinate variance of nearest rounding in the same
model. Expected receiving SSE under feedback is this variance times
the squared Frobenius norms of the difference and terminal maps
added together. The nearest-rounding counterpart uses the squared
Frobenius norm of the original map. Equivalently a path helps
in mean when twice the sum of neighboring signed weight inner
products exceeds the sum of squared column norms after the first
column. This expectation is a geometry diagnostic. The live
admission check uses the measured states and the spectral bounds.

For signed nearest-column paths of at most 32 lanes, the ratios
below use head-specific paths on Wan. A ratio above one means an
increase in squared error.

| Map | Weight-only predicted ratio | Median observed INT8 pre-receiver SSE ratio |
| --- | ---: | ---: |
| Wan implicit im2col | 1.454 median | 1.346 |
| Wan temporal Winograd | 1.445 median | 1.452 |
| Fixed-W8 GEMM | 1.557 | 1.518 |

The prediction exceeds one for every tested path family and map,
including the case with exact elimination of the terminal term.
Some individual inputs still benefit. The result identifies the
interior weight variation, rather than only the path reset cost,
as a limit in these examples.

## Learned receiver checks

At absolute RMS 1/16, the INT8 nearest-rounding reference has
8 of 12 passing implicit im2col cases and 12 of 12 passing Winograd
cases. Signed 32-lane nearest paths have 6 and 11. INT8 correction
of the terminal states gives 6 and 12. On Wan E4M3FN, terminal
correction after a head-specific Winograd path reduces the passes
from 12 to 8. The two-panel shared path keeps its own single
activation encoding. Its INT8 pass counts after correction are 6
and 11. The shared and head-specific variants therefore have
different numerical and data-reuse contracts.

In INT8 Wan, feedback with terminal correction reduces the median
difference-state energy cap to 0.836 of the original nearest cap
for implicit im2col and 0.822 for Winograd. Neither that bound nor
the ordinary source bound certifies a Wan case at the tested
1/8 through 1/128 tolerances. The median difference-state cap on
the repaired candidates is still 440 and 366 times their actual
receiving SSE. At GEMM relative RMS 1/64, all 48 original INT8
outputs pass in the observed arithmetic. None of the tested
source envelopes certifies them. These data preserve both realized
accuracy and the uniform guarantee over each stated observation.

## State and work

For the nearest paths of size up to 32, INT8 has one gap state.
The tested E4M3FN inputs need at most ten gap states per path in
implicit im2col, nine in Winograd, and eleven in GEMM. Exact
enumeration checks equivalence of the sequential carry and an
integer segmented-prefix implementation on small mixed-spacing
paths. The hardware costs of an exponent-keyed state, bank reads
and any coordinate gathering are outside the measured quantities.

The experimental correction uses 24 terminal values for GEMM,
288 for the Wan direct form and 216 for its transform form. Dense
packing would take one, two and one extra K256 operand payloads
respectively. These are counts of the new logical operand, not
native convolution schedules, matrix issue times or total energy.

## Evidence

The [final hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50116576957)
verifies 164 exact controls and 288 learned encoding/receiver
rows. It checks legal bracket selection, the difference-map
identity, the conditional normalized bounds and the uniform
mean-square formula on an exact discrete control. Three successful
snapshots agree on their overlapping data. Two earlier attempts
stopped at a name collision in command-line path handling or in
the discrete control. Both were corrected. The [archive index](index.json)
binds the runs with 181 frozen sources and inputs.
