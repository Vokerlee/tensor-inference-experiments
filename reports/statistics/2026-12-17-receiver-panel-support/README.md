# Convolution readouts and dense output panels

Both implicit im2col and spatial Winograd \(F(2,3)\) can implement the
same \(3\times3\) convolution on a matrix accelerator. This replay
compares their required work at the graph boundary. Each of the two
output rows can supply its left value \(L\), its right value \(R\), or
their difference \(R-L\). A sibling can request spatial values
independently of the contrast. Native spatial values include the
convolution bias, which cancels out of the linear difference.

For one fixed N128 panel, Winograd issues the union of the planes
needed by any requested readout in the panel. For im2col, each spatial
row needs one or two independently fused spatial directions, given
by the rank of the requested forms from \(\{L,R,R-L\}\). The source
[contrast experiment](../2026-12-17-contrast-operand-lowering)
derives the input-difference direction that uses the same reduction
length \(9D\) as either native output. Each direction counts
\(\lceil 9D/256\rceil\) K256 issues and each Winograd plane counts
\(\lceil D/256\rceil\), where \(D\) is the effective number of input
terms per spatial tap. The count excludes operand preparation, the
input bank schedule, and result delivery. For a full output tile with 64 input terms per spatial tap,
im2col and Winograd issue 20 and 16 packets at K128, and 12 and 16
at K256. A separate [matched bank replay](../2026-12-17-window-read-retention)
with the same 64 input terms exhibits a corresponding reversal in
last operand arrival. Counting issues and scheduling the feeder
are distinct tests, with different units and scopes.

## Packing and graph demand

For a plane-demand set \(S_i\) for each of the \(N\) output lanes,
let \(D_P=\sum_{i<j}|S_i\triangle S_j|\) denote pair disagreement.
If one plane has \(t\) live lanes in the panel, it adds \(t(N-t)\)
to disagreement and \((N-t)/N\) to the union cost above mean demand
when \(t>0\). For \(N\ge2\) this gives
\[
\frac{D_P}{N(N-1)}
\le
\left|\bigcup_i S_i\right|-\frac1N\sum_i |S_i|
\le
\frac{D_P}{N}.
\]
The sum of each lane's \(N-1\) smallest distances to others, divided
by two, lower-bounds the disagreement over any partition. The
resulting union bound is combined with the plane occupancy bound.
For width two, minimum union cost reduces exactly to minimum
pairing cost in the symmetric-difference metric. With lane masks
(7,1,2,4), the occupancy bound is three and the exact cost is five.
The replay verifies the projected forms with 4,096 basis checks.
The combined bound improves on occupancy alone in 638 of 1,800
small exact controls and attains the exact cost in 1,030.

In a 256-output control, two sibling lanes request both left spatial
values. Spreading them across the two N128 panels restores all
32 planes. Grouping them in one panel needs 28 planes. The same
permutation reduces the im2col spatial directions from eight to six.
Both routes execute the same readouts.

## Learned convolution fragments

The replay reuses archived LTX plane products, biases and spatial
results from nine sampled calls, up to two regions per call. Fifteen
regions each contain eight spatial tiles. Reconstruction is compared
with the saved FP32 spatial output using a rounding envelope.
Reconstructed signs select the exact piecewise-linear ReLU readout.
These diagnostic consumers and sibling masks describe hypothetical
downstream graphs. A graph-only permutation uses sibling masks before
values are observed. Sorting channels with a whole tile's signs
serves as a retrospective control.

| Demand | Native Winograd planes | Native im2col directions | Graph-only Winograd planes | Graph-only im2col directions |
| --- | ---: | ---: | ---: | ---: |
| Linear contrast | 10,752 | 1,792 | 10,752 | 1,792 |
| Linear contrast and scattered sibling | 13,440 | 2,688 | 11,136 | 1,920 |
| ReLU contrast | 14,285 | 3,567 | 14,285 | 3,567 |
| ReLU contrast and scattered sibling | 14,312 | 3,572 | 14,312 | 3,572 |

The complete spatial Winograd count is 14,336 planes. For ReLU
contrast without siblings, the independent occupancy bound is 8,471
planes and per-tile sorting with complete sign information attains
9,707. Per-plane compaction can attain the independent bound by
changing the output-channel grouping separately for each plane.
It saves 44,454 Winograd K256 issues in that case. Its logical
movement count includes 1,756,592,640 bytes of moved weight columns,
3,794,360 scatter bytes, and 1,897,180 index bytes. These counts
describe the declared layout mapping. A device with pre-resident
permutation support could realize different traffic.

Using one or four modeled ticks per issue and 512 or 4,096 bytes
per tick for serialized movement, compaction improves on the native
layout in 64 of 480 cases, all for linear contrast with siblings.
Static graph packing improves in 132 cases. Compaction never
improves on the graph layout in that grid. Static placement assumes
permuted weights and coordinate metadata are already available.
ReLU sign-based masks alone therefore do little for the native dense
panel despite a much smaller per-plane occupancy bound.

## Deciding before issuing a shared term

For one row the common Winograd contribution shifts both
preactivations by the same value \(c\). With known terms \(a,b\), the
ReLU contrast is \(\max(0,b+c)-\max(0,a+c)\). When an interval for
\(c\) lies entirely in an all-active or all-inactive branch, the
contrast is constant on that interval. Equal known terms and exact
singleton intervals also give a constant. The returned constant
may differ from an evaluation with \(c=0\). An earlier sibling
requiring the original spatial value prevents this omission.

In the LTX diagnostic, an interval built retrospectively from
observed plane extrema after the noncommon plane values are
available leaves 14,326 of 14,336 planes live for ReLU contrast
alone. A separate causal replay uses one temporal pair and one
spatial position per call from six archived Wan W8 cases. It
compares exact decoded arithmetic for the 128 output lanes with a
direct convolution reference. After the other three temporal
planes, each of the nine spatial taps has one outstanding K256
fragment for the common plane. Bounds on these fragments use
current activation extrema and static positive and negative weight
mass. The replay verifies 3,645 scalar interval controls.
At group sizes 16, 64 and 256, all six panels still need all nine
fragments. After eight issues, the group-size-16 certificate
certifies between zero and twelve lanes per call. A retrospective
zero-fill test succeeds on 97 to 117 lanes. Those tests ask
different questions. Applying the group-size-256 bound across
one call uses 4,608 scalar products and 4,590 min/max comparisons
in this accounting, with zero skipped panel issues. The replay
covers the decoded, exact contrast without bias and leaves native
floating-point equivalence and model quality to separate tests.

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49988803389)
finished in 21.45 seconds with peak process memory of 124,812 kB.
The [index](index.json) binds 73 source and input files and preserves
the earlier run logs. Four successful versions agree on overlapping
results. Three intermediate versions exposed the archived tile order
mismatch and one exposed a missing singleton interval case.
