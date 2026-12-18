# One source with identical operand packets and incompatible convolution choices

This replay studies 12 paired temporal windows from six archived
Wan convolutions in three learned layers. Each case takes four
native BF16 frames from an archived region. Two adjacent
three-frame convolutions share the middle two frames. The same
prepared W8 filter bank produces both output vectors. The receiver
subtracts the two outputs after independent channelwise RMSNorm,
with epsilon 10⁻⁸ under the preserved normalization convention.
This is a diagnostic continuation of archived convolutions.

The reference computes both spatial outputs with direct K128
BF16-source contributions. The two candidate lowerings use K256
E4M3 activation packets: implicit im2col with repeated source
windows and temporal Winograd with an exact input transform. The
model rounds the accumulation to FP32 after each K fragment in
its declared stream order. The Winograd weight transform is exact
on the prepared W8 coefficient lattice. Its inverse signs are
folded into the coefficient streams of the two spatial outputs.
The model accumulates the signed partials directly into these
outputs, with a rounding order specific to that placement.

## The same two packet streams require different paths

Condition on both sets of E4M3 codes, their shared packet scales,
signed zero codes and each stream's extrema. In each lane, the
four temporal transform equations couple the four original
coordinates. The solver enumerates the two middle BF16 values
and finds the legal outer endpoint values by interval queries.
It pins one lane for every observed packet extremum. The exact
lane enumeration is complete for all 27,648 tap/channel lanes
on the declared common native lattice and anchored subset.

The replay uses two types of endpoints. It finds attainable
linear support extremes in the feasible set. It also walks toward
the directions in which the two normalized candidates have the
largest local preference difference. At each step it snaps to
feasible native BF16 values in the joint cells. All comparisons
recompute the reference from the same raw source on both paths
and re-encode every proposed source into both packet streams.

| Relative error budget | Captured regions admitting im2col / Winograd | Regions with differing admissible menus along the preference paths | Regions containing both an im2col-only source and a Winograd-only source | Regions admitting a route at some points and requiring fallback at others |
| --- | ---: | ---: | ---: | ---: |
| 1/8 | 7 / 12 | 12 | 10 | 10 |
| 1/16 | 0 / 10 | 11 | 2 | 11 |
| 1/32 | 0 / 1 | 1 | 0 | 1 |

For example, at archived call 63, pair 0, the captured source
admits Winograd at 1/16. An alternative admits only im2col.
Both alternatives produce the same two streams of codes and
scales. Thus observing both messages is insufficient for a
guaranteed choice between the two low-precision paths in this
case. An additional observation of the original source or a
wider fallback changes the available information or action menu.

## How stronger messages reduce the ambiguity

Across two tested directions and 12 regions, the median supported
directional width of the joint cells is 18.26% of the width with
raw cells and extrema alone. These widths concern the declared
anchored subset, directions and native lattice. The joint-code
family still contains pairs with disjoint relative-error balls
in all 12 regions at 1/8. This precludes any fixed output function
of that joint message from meeting the tolerance on both members.

In a stronger family, preserve every raw and transformed lane's
absolute residual as well. Of 27,648 tap/channel lanes, 1,234 have
a nontrivial legal sign change. At 1/128 the tested endpoints
have disjoint tolerance balls in six regions. At 1/8 only one
region changes the im2col admission, with Winograd still admissible.
Finally, 156 disjoint pairs keep the complete signed residual
multiset in both representations. Their endpoints produce no
separation or admission change at the sampled thresholds. The
paired search chooses a feasible family and leaves open other
joint histogram-preserving assignments.

## Observation and verification scope

The joint encoding is an information control. Under the declared
four-stream packing, acquiring the unselected E4M3 view requires
another transform or gather and another 36 scale selections on
9,216 activation scalars. Temporal Winograd uses four additions
or subtractions per tap/channel lane for its forward transform.
If the extra view is materialized, it includes 9,216 bytes of codes
plus scale metadata. Fused acquisition may change the storage and
traffic costs. The witness search has access to the original BF16
lattice and is run offline. The replay makes no timing, energy,
full-model accuracy or deployed policy claim.

The [initial run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50192108884)
and the [preference-path replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50192550736)
agree on the shared admission and separation results. The solver
checks 731 exact controls, including exhaustive small-domain
comparison of the support and nearest-point calculations. The
[independent verification](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50192969142)
reconstructs 300 sources, checks both code streams using another
encoder and repeats 3,000 relative decisions and 133 verified
separations with independent FP32 accumulation and decimal RMS
evaluation. The [archive index](index.json) binds 40 source objects,
the full endpoint patches and three hosted verification logs.
