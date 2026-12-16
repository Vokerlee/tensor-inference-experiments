# Shift radius and selective refinement across matrix/vector receivers

The [hardware convolution captures](../2026-12-16-conv-receiver-energy)
replay both packed implicit im2col and F(2,3) Winograd with their
original rounded packet prefixes, captured SANA/LTX inputs and
synthetic filters. Compare spatial outputs, ordinary ReLU, a ReLU
threshold control, and horizontal differences. Pull the contrast
back through each lowering's coefficient rows before bounding it.
The [learned GEMM capture](../2026-12-16-learned-column-observer)
replays all seven nonempty K256 masks for ConvNeXtV2 fc2 with
learned weights and 48 matched BF16 rows. Compare preactivations,
ReLU, and an imposed recomputed RMS readout. Both experiments
use 4-bit and 8-bit signed activation quantization. Each receiver
uses the same supplied reference scale across policies.

## Two-sided bound on the exact certificate

Within a packet, write the centered variances of the rounding
errors and receiving weights as `a` and `b`. The usual Cauchy
radius uses `ceil(sqrt(a b))` before division by the packet size.
Any integer exponent `j` gives an arithmetic upper bound
`(a 2^j + b 2^-j)/2`. Start at the exponent selected from the
two bit lengths. If the shifted terms are `A, B`, move up
when `2 A < B`, move down when `2 B < A`, and otherwise stay.
The result is the minimum over all integer shifts. It is
monotone in both variances and its pre-ceiling inflation is
at most `3/(2 sqrt(2))`.

The model also brackets the exact integer radius from below.
If `U` is the rounded shift upper bound, the lower estimate is
`floor(15 (U - 1)/16) + 1` for positive variances. It follows
from the strictly smaller than 16/15 inflation. The lower
estimate can reject the exact certificate when the corresponding
receiver bound already exceeds the budget. The upper estimate
accepts it when it passes. If those tests differ, use the exact
radius. Rejection by this rule concerns the sufficient
certificate, even if the realized quantization error would pass.

For RMS, the squared coordinate intervals bound the squared
matrix-output error `E`. With fixed reference energy `A`
including its epsilon contribution, test
`4 k^4 E <= (4 k^2 - 1) A` for normalized RMS error at most
`1/k`. The exact replay separately checks the actual normalized
readout by a signed radical comparison.

## Refinement accounting

Independent-decision accounting charges the nonzero root terms
at each tested prefix or mask. The reused baseline charges each
packet and output-coordinate root once per input case, receiver
and tolerance. The corresponding guarded model requests an
exact root only if the packet occurs in an ambiguous decision
and the shift bracket leaves its rounded radius unresolved.
This models memoization within the declared case. It does not
estimate comparison or shift latency, price variance acquisition,
or measure hardware energy. The replay itself computes all exact
roots to verify the modeled gate.

A stronger reused baseline also shares one exact root among
weight variances that differ by powers of four in the same
packet. With the common live error variance, taking a root
for the largest member suffices for all members. Downward shifts
round upward, using `ceil(ceil(x)/m) = ceil(x/m)` for a positive
integer `m`. The auditor verifies this reconstruction for
every group. Both baseline and guarded counts use the same
groups, and skip roots for zero variances.

## Results

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49880269373)
evaluates 256 convolution path cases, 672 learned GEMM masks,
and 1,764 integer radius controls. Across 85,920 receiver and
tolerance decisions, the two shift bounds settle 85,495, with
425 exact refinements. The resulting decisions equal the exact
certificate throughout. Used alone, the bit-length upper bound
admits 20,942 cases and the adjusted monotone bound admits
21,127, compared with 21,258 under the exact radius.

| Matrix execution path | Decisions | Exact refinements | Reused and grouped roots, baseline | Reused and grouped roots, guarded |
|---|---:|---:|---:|---:|
| Packed implicit im2col | 55,296 | 219 | 131,928 | 2,272 |
| Winograd F(2,3) | 24,576 | 149 | 74,880 | 2,155 |
| Learned GEMM | 6,048 | 57 | 331,776 | 11,776 |

Within the accounting model, the gated root count decreases from
538,584 to 16,203 when compared with cached and grouped exact
roots. Reusing the scaled coefficient groups reduces the
Winograd exact baseline from 177,408 to 74,880 roots by itself.
The learned GEMM has no such within-packet grouping in these
weights. This comparison does not imply a corresponding
throughput or energy improvement.

At 8 bits and tolerance 1/64, the exact ReLU-bound rule admits
prefixes summing to 1,224 im2col packets and 478 Winograd packets.
The monotone upper bound alone retains 1,224 and 474, respectively.
For the learned GEMM at the same width and RMS tolerance, all
336 visible cases pass but none of the tested bounds certifies
one, including the exact square-root version. The choice of
error enclosure can therefore dominate the choice of radius
arithmetic. Full-model task quality remains outside the experiment.

The [archive index](index.json) binds frozen inputs, complete
evidence and the raw hosted logs. The earlier runs establish
decision equivalence and add candidate reuse before the shared
scaled-root audit.
