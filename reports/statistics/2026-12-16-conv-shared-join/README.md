# Shared filter coefficients and preactivation information at a vector join

The [earlier vector-join experiment](../2026-12-16-conv-vector-join)
found a large gap between independent branch certificates and
realized error for a signed contrast. This replay holds the same
16 four-tile SANA/LTX cohorts, two model service regimes,
synthetic filters, join coefficients, ReLUs, and INT8 im2col
and Winograd precision menus. All comparisons use the same
supplied exact normalization of the final readout. The test
separates shared filter information from the information about
the reference preactivation of each branch.

Pull each candidate's rounding residual into the common original
filter coordinates. For direct convolution retain the residual for
each window copy. For Winograd use the exact spatial inverse
of the prepared activation transform, in the archived integer
units. The original-weight coefficient box is shared by
all tiles in the cohort. For each branch, enclose the reference
and changed preactivation, then classify ReLUs whose inputs
are guaranteed active or inactive. An unresolved branch keeps
its signed interval. A certified active pair can use the
coefficient support of the sum or difference of the residual
rows instead of the sum of two independent supports. Pair
positions (0,1) and (2,3) are fixed. Intersect the new bounds
with the prior signed coordinate bounds. The exact-preactivation
hint supplies the reference value to the branch ReLU difference
calculation and its active/inactive check. It conveys no residual
dot-product value.

## Results

Counts are admissible candidate sequences, summed over the 16
cohorts once per join. Only the exact-error control reads the
realized end-to-end difference.

| Bound and supplied information | Sum | Contrast |
| --- | ---: | ---: |
| Prior independent branch intervals | 22,820 | 454 |
| Original coefficient boxes, independent branches | 22,974 | 454 |
| Original coefficient boxes, shared active pairs | 23,362 | 454 |
| Exact branch preactivations supplied, independent branches | 41,352 | 18,282 |
| Exact branch preactivations supplied, shared active pairs | 41,744 | 18,282 |
| Realized error control | 42,849 | 42,661 |

Of the 32 modeled times per join, shared pairs without the hint
improve on the independent original-coordinate baseline in two
sum settings and zero contrast settings. With the hint the
paired comparison has the same improvement counts. Under both
information controls, exact same-coefficient coupling tightens
many internal signed intervals, including for the contrast.
The contrast admits no additional complete sequence from these
pair refinements. Supplying the preactivation instead improves
the best time in 12 sum and 10 contrast settings compared with
the independent original-coordinate baseline.

In a positive-filter LTX-128/9 sum case, the best modeled
producer times are 238 for the prior certificate, 231 for
the independent original-coordinate version, 221 for shared
pairs and 219 in the realized error control. The difference
between 231 and 221 is available to a serialized tail cost
if site-ready information can be obtained before admission.
In one positive-filter SANA/4 case, both joins improve from
346 to 269 model slots when the preactivation is supplied.
Coupling the paired weights leaves that optimum unchanged.
The preactivation control includes unavailable offline
information. The timings stop at the last producer vector.
They include no cost of preactivation acquisition, spatial
residual reconstruction or join evaluation, and represent no
device or energy measurements.

The independent checker verifies 576 spatial basis identities.
It rebuilds native quantization and spatial residuals, checks
their dot products against the archived exact per-prefix
errors, and compares 85,698 certificate cases using scalar
corner evaluation and 85,698 precedence-graph timing replays.
It reproduces the earlier receiver and exact-error controls.
The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49752746434)
and [archive index](index.json) preserve the independent audit
and all inputs needed to reproduce the experiment.
