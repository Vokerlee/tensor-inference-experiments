# Joint ReLU support for rounded convolution operands

Replay the [receiving-budgeted convolution cases](../2026-12-16-conv-budgeted-issues).
The matched im2col and Winograd F(2,3) paths use the same archived
SANA and LTX spatial input slices, deterministic synthetic filters,
and receiving bias and ReLU. Each candidate rounds a 256-lane block
to the existing INT4 or INT8 scale convention, replacing two
logical K128 issues with one conditional K256 issue. Both paths use
the same rounding, weight families and fixed prefix order as their
parent cases. Four output channels are active in the logical N128
panel.

Let z be the reference preactivation and e the signed operand error
after the matrix product and any inverse. The two positive parts of
the change in ReLU are max(0, min(e, z+e)) and
max(0, min(-e, z)). For a compact convex joint uncertainty set of
(z,e), their worst values follow from minimizing directional
supports over the interpolation parameter in [0,1]. This follows
by exchanging the maximum over the set with the minimum over the
linear interpolation. A finite direction set gives valid upper
bounds. The mathematical dependency follows from using the same
weights for the source and residual terms. The minimax step uses
[Sion's theorem](https://doi.org/10.2140/pjm.1958.8.171).

For each destination we evaluate support over a box of weight
intervals. Implicit im2col uses the spatial coefficients and Winograd
uses the coefficients aligned with its signed inverse. We compare
the previous separate preactivation and error enclosure, the joint
support at the two endpoint directions, and the joint support on a
five-point grid. Each is evaluated with a whole 256-lane weight
range or with eight 32-lane ranges. Budgets remain the existing
reference-scaled L-infinity tolerances. The realized comparator
uses actual weighted errors along the same prefix family.

## Findings

The analytic control uses one weight s in [0,1], z=1−2s and e=s.
The two endpoint supports give an upper bound of one, while the
exact maximum is one half. The interior grid direction attains the
exact value. Across 7,500 signed rational box controls, exact
direction minimization equals the corner-and-intersection oracle.
The five-point bound is strictly above exact support minimization
in 536 controls.

Across 256 archived path cases and 2,048 repeated path, receiver
and budget settings, the added directions and finer weight ranges
leave every admitted prefix unchanged. In 1,522 settings, the fine
five-direction bound still admits fewer blocks than the realized
receiver comparator.

At tolerance 1/64 for ordinary ReLU and INT8:

| Path | Separate enclosure | Fine joint enclosure | Realized prefix |
| --- | ---: | ---: | ---: |
| Implicit im2col | 3,806 | 3,806 | 2,516 |
| Winograd F(2,3) | 1,758 | 1,758 | 1,052 |

The counts sum modeled matrix issues over 64 matched cases. With
local accumulation and external inverse, im2col uses fewer counted
matrix interface bytes in 14 of these cases under both certificates.
The realized prefix comparison gives 52 cases. A wider search over
the directions, a richer weight model and the direct use of
weighted residuals are distinct changes. The present result
establishes an admission plateau for the tested choices and
tolerances.

The extra grid directions require seven additional absolute
reductions per selected block under a direct implementation with
reused endpoint statistics. The fine groups need eight interval
pairs instead of one before any compression. The study prices no
physical observer, transform service or weight access and gives
no whole-network accuracy, latency or energy measurements.
The negative result uses synthetic filters even though the input
slices come from captured models.

## Reproduction

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49723422060)
uses an independent computation of positive and negative lane
masses, the archived reference and rounded prefix replay, and the
rational oracle. The source and raw captures are pinned by Git
blobs. The [archive index](index.json) identifies the results and
original compressed job log.
