# Matched operand lowerings for a linear convolution contrast

The receiver asks for the difference between adjacent convolution
outputs. The matched paths are full convolution followed by the
difference, direct GEMM on input differences with the original
filter, direct GEMM with a differenced filter, and Winograd with
the contrast folded into its inverse. With a linear receiver and
a shared bias, the first three paths agree algebraically. The
Winograd contrast drops one of four transform positions along
the observed axis. The [earlier Winograd pruning study](../2026-12-16-conv-fused-contrast)
verifies this projection and its limitations with nonlinear
receivers and sibling outputs. This study adds matched implicit
im2col schedules.

For a horizontal contrast in a spatial F(2,3) tile, let D be the
input-channel count at each filter position and K the reduction
width. Under the declared one-output packing, the issue counts
for the two contrast outputs are
\[
 2\lceil 9D/K\rceil,\quad 2\lceil 12D/K\rceil,\quad
 12\lceil D/K\rceil
\]
for input differences, differenced weights and projected
Winograd respectively. A shared linear readout permits these
forms. Intermediate spatial nonlinearities and other consumers
of the individual spatial values impose separate obligations.

## Matched learned convolution arithmetic

The six temporal samples use archived Wan VAE BF16 activations
and the actual prepared W8 coefficient banks from three
256-input convolution layers. Each case delivers 128 output
channels for one temporal contrast. The one-dimensional
Winograd alternative transforms the temporal axis and
uses the original 3×3 spatial support. The exact reference
uses the decoded saved W8 coefficients in all paths. The
finite model rounds partial reductions and additions to FP32
in declared order. The transformed and differenced routes can
either hold the decoded filters exactly or requantize the
prepared K groups to W8. Activation scales derive from the
current block.

| Temporal route, INT8/W8 | Median relative RMS across six matched cases |
| --- | ---: |
| Full spatial-temporal convolution and subtraction | 7.70% |
| Input differences then convolution | 2.97% |
| Differenced weights | 7.87% |
| Projected temporal Winograd | 4.51% |

Input differences give the smallest INT8/W8 error in all six
cases. No INT8/W8 route meets 1/64 relative RMS in this panel.
The exact-filter activation-quantized full and differenced-filter
paths have identical realized squared error in all six cases,
because the same K256 source blocks quantize consistently before
applying the algebraic filter difference.

Horizontal numerics use 48 matched prepared-filter fragments
from the [SANA archive](../2026-12-16-sana-preparation-cut).
Each fragment pools only the sampled input-channel filters of
one learned output. The same dyadic activations and prepared
weights feed all four paths. Median INT8/W8 relative RMS is
1.76% for full, 1.73% for input differences, 3.06% for
differenced weights and 1.33% for projected spatial Winograd.
These are partial convolution contributions and different
inputs from the full-width Wan temporal tests.

For the absolute error control on SANA, the budget is supplied
as a declared fraction of the exact contrast peak. The
pre-issue certificate bounds decoded operand perturbations
using source extrema and static signed weight sums, with a
separate conservative FP32 allowance. It also checks a
symmetric norm bound and uses the tighter certificate. The
bounds require no additional matrix product once the source
statistics are available. At 1/64 of the supplied peak,
actual INT8/W8 passes number 21, 21, 11 and 28 out of 48 in
the four-route order above. The tested certificate admits
zero at that budget for every route. At 1/16 it certifies
zero, one, zero and four. The reference peak in this test
is retrospective. Acquiring an early relative-error budget
remains a separate question.

## Matched bank and matrix schedules

A separate horizontal timing comparison models two adjacent
F(2,3) tiles. Contiguous 16-value bundles share their bank
write and read timing and stand for simultaneously accessible
BF16 cells in the declared bank map. Ingress writes 128 values
into one of two bank groups per tick. The model tests shared
and split read/write ports. A finite prep unit computes and
retains source differences or separable transform intermediates.
A deterministic backward prep schedule fixes their deadlines;
then a latest-read solver places one source read per bundle
and checks every use. The array uses K128 or K256 with 128
output lanes. Its RHS cache either starts empty or starts in
the steady state for repeated traversal. A modeled local
inverse and return link deliver the same four contrasts.
The reported schedules are feasible for their declared port
capacities and checked staging peaks. Other prep and issue
orders may produce different results.

Across 192 cold profiles the earliest modeled path is input
differences alone in 108, differenced weights alone in 78,
a tie between them in four, and full convolution in two.
Spatial Winograd is a winner in none of the cold profiles.
On the 128 profiles also evaluated with warm weights and no
staging cap, the fastest route changes in 26 and Winograd
wins ten. Of those ten, eight fit an 8 KiB result arena and
none wins under a 4 KiB arena with the other stated limits.

For 128 channels, K128, split bank ports, eight prep bundles
per tick, and a four-tick matrix issue, the cold model favors
input differences at tick 218. With the RHS resident, projected
Winograd finishes at tick 159 in the 8 KiB result arena.
Its output-major schedule requires 6,656 B of result storage.
The 4 KiB arena favors input differences at tick 170, with
2,048 B of result storage. Both winning routes fit in 8 KiB
of source staging. This compares completed contrast vectors
under explicit stage and residency assumptions. It does not
combine the Wan or SANA quality data with a claim of device
energy or throughput.

## Verification

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49986712186)
uses immutable tag `snapshot/contrast-operand-lowering-v8-20261217`.
It verifies 576 basis and finite arithmetic cases and 144
interval controls. It audits 128 distinct cold-to-warm
LRU transitions against direct cache enumeration. The
[archive index](index.json) binds 64 source and input blobs.
The initial INT4 control had an incorrect covering-scale
expectation, corrected before the later replays. The
preliminary finite certificate was replaced by one that
scales its subnormal allowance with the inverse coefficient.
The source identities and matching evidence remain archived.
