# Rounded convolution issues under a common receiving-error budget

This experiment compares implicit im2col and Winograd F(2,3) on
contiguous 256-channel spatial input slices from saved SANA and LTX
decoder captures. LTX contributes a spatial slice of its Conv3D
source. Each slice uses two deterministic synthetic filter families,
positive and mixed-sign, with four active output channels of a
modeled N128 output panel. The paths share the same exact spatial
filter, activation patch and receiving ReLU; the threshold case
uses a shared bias chosen from the reference to stress the bend
of ReLU. The exact filters and inverse give the same unrounded
convolution output in both realizations.

Each 256-lane block can remain exact (two logical K128 issues) or
round using a covering power-of-two scale and signed INT4 or INT8
nearest-even codes (one conditional K256 issue). Direct rounds a
tap-major block for a particular output window. Winograd rounds
after the exact input transformation for each coordinate. Both
narrow modes use one scale per issue and the same padded 256-byte
LHS service. This does not assume a deployed INT4 or INT8 matrix
contract on a specific device. The [exact packing baseline](../2026-12-16-conv-packet-coalescing)
had no Winograd issue savings for its exact narrow grids.

## Certificates and placement

Let S be the signed sum of the activation residuals in one block
and A their absolute sum. From the minimum and maximum aligned
weights compute their midpoint m and half-range r. The receiving
dot error lies in [mS − rA, mS + rA]. A symmetric control uses
A times the maximum absolute weight. The signed interval
retains a bounded amount of cancellation while propagating
through the inverse and the window placement. A ReLU-aware bound
uses an upper reference-preactivation enclosure computed with
the same two statistics on the original activation; it evaluates
the signed error endpoints at that upper preactivation.

For each path, all methods scan the same block order, sorted by
the maximum symmetric local error bound. At each tolerance they
select the longest admissible prefix in that order. The
realized-error comparator uses exact dot contributions and the
same receiving operation. The tolerance is a declared fraction
of the common reference pre-bias maximum absolute value, with a
unit floor. This is a fixed-order comparison. It does not claim
globally optimal subset selection or a deployed end-to-end budget.

The reported interface traffic includes each padded issue, two
bytes per narrow issue's scale, and either 512 bytes per returned
partial or 512 bytes per completed dot product if reduction stays
inside the matrix service. The latter gives four direct and
sixteen Winograd returns before inverse. These are numerical and
relative traffic controls. Observer speed, whole-model accuracy,
additional transforms, actual FP32 arithmetic, and energy require
other evidence.

## Results

The 256 audited path cases form 128 im2col/Winograd pairs and
2,048 receiver/budget/path settings. The signed certificate
admits a longer prefix than the symmetric bound in 702 settings,
all in the positive-filter family. Both certificates select the
same prefixes for the mixed-sign family. The ReLU-specific upper preactivation bound
adds a larger admissible prefix in one of 2,048 settings.
That witness is an LTX direct INT4 threshold case at tolerance
1/16: the signed method admits 25 narrow blocks, the ReLU-aware
method 28, and exact post-ReLU evaluation admits all 36. The
contact with the nonlinear receiver can matter while a loose
upper-preactivation estimate rarely certifies it.

At tolerance 1/64 for ordinary ReLU, issue counts summed across
the 64 matched filter/slice cases at each width are:

| Path and width | All wide | Symmetric certificate | Signed certificate | Exact receiver prefix |
| --- | ---: | ---: | ---: | ---: |
| im2col INT4 | 4,608 | 4,318 | 4,279 | 3,585 |
| Winograd INT4 | 2,048 | 2,048 | 2,041 | 1,582 |
| im2col INT8 | 4,608 | 4,064 | 3,806 | 2,516 |
| Winograd INT8 | 2,048 | 1,900 | 1,758 | 1,052 |

The realized-error column is the best prefix under the exact
finite receiving oracle. It prices no extra oracle computation
and leaves other subsets outside the comparison. The signed
observer reduces Winograd INT8 issues by 290 in this setting
relative to the all-wide Winograd model. Direct also becomes
more competitive when K reductions are local. At INT8 and 1/64,
ordinary ReLU, the signed certificate makes direct's counted
local-retirement traffic smaller in 14 of 64 comparisons, up
from six with the symmetric certificate. With per-issue
retirement, Winograd has lower counted traffic in all 64.

This crossover follows directly from the interface contract.
Let d and w count the accepted narrow blocks for im2col and
Winograd. Under local reduction the direct-minus-Winograd byte
difference is 4,096 − 254(d − w). Direct wins this measure for
d − w ≥ 17. With a separate return per issue the difference is
30,720 − 766(d − w), positive throughout the declared geometry.
The byte expressions cover the declared matrix interface.
Inverse work and raw result scratch require their own accounting.

The [successful hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49721880505)
reproduced the exact reference agreement, both INT rounding
policies, the receiver envelopes, every reported prefix, and
three modified-record rejections. An initial run exposed an
opposite sign in the independent verifier's synthetic filter
formula. The corrected audit validates the byte-identical
producer payload. Complete evidence is in the
[indexed archive](index.json).
