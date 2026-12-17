# Relative sign observations for matched convolution formats

Compare banked implicit im2col and spatial Winograd \(F(2,3)\) at the
prepared-activation range boundary. Both routes use the same archived
\(4\times 4\) BF16 input tile and produce the same four spatial outputs
of a dense stride-one \(3\times3\) convolution. The frozen protocol
gives 12 input groups from LTX and 20 from SANA, with 256 channels per
group. The replay verifies the capture hashes and exact BF16 source
representation. Four deterministic signed synthetic filters provide a
common arithmetic receiver and exact wide reference. This comparison
models the two feed paths and arithmetic. It does not time the banks,
observer, transform, or matrix engine.

## Range observation and representation

All 36 packed im2col issues per group can derive a covering scale from
source magnitudes alone. Exact Winograd preparation gives 16 coordinate
packets with the same 256-lane grouping. If the observer knows absolute
values and relative signs within a set of connected groups, its
worst-case coordinate magnitude is the sum of absolute contributions
from those groups. Each group can be reversed independently without
changing the observed information. Aligning the group signs for an
output coordinate attains the bound. Taking the maximum over channels
therefore gives an exact robust peak at this observation boundary.

The plans compare independent magnitudes, relative signs within each
row or each column, relative signs within each of the four parity
classes of spatial coordinates, and the exact prepared range. The
adaptive one-pair plan starts from magnitudes and chooses at most one
relative sign per channel tile. It uses only coordinates exceeding the
common INT8 offer and scores source pairs by the number of such
coordinates they could bring inside the offer if the two terms cancel.
It breaks ties using the summed possible remaining slack. It asks for
the selected sign only after ranking those possibilities. The same
pair choices are reused for the INT4 comparison.

Each packet is encoded with symmetric nearest-even INT4 or INT8 and a
covering power-of-two step from its observation plan. The exact
reference computes the convolution in the two layouts with exact integer
arithmetic, compensating the fixed scale of the transformed filters.
The checked references agree at all spatial outputs. The experiment
also uses one common power-of-two scale offer per group from the peak
of the untransformed BF16 tile. This covers all im2col issues and tests
which Winograd packets can reuse the same offer. An alternate offer
doubles that scale. This is a joint feasibility reference, separate
from the per-packet scales used to evaluate the output error.

## Range feasibility

There are 512 Winograd packets in 32 groups. A group fits when all 16
packets fit the offered scale. The table shows INT8 packet and group
admission, plus the total relative sign disclosures across the input
groups. The exact-range row is the arithmetic reference and can obtain
the peak from the actually transformed packet.

| Observation plan | Packets at common offer | Groups at common offer | Groups at double offer | Equal exact packet headers | Relative sign bits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Magnitudes | 52 | 0 | 7 | 89 | 0 |
| One adaptive pair | 76 | 0 | 7 | 94 | 399 |
| Full rows | 347 | 0 | 10 | 340 | 76,417 |
| Full columns | 340 | 0 | 13 | 344 | 76,404 |
| Parity classes | 337 | 0 | 15 | 352 | 73,102 |
| Exact prepared range | 449 | 0 | 15 | 512 | — |

Even exact Winograd peaks need a larger step in at least one packet of
each group at the original INT8 offer. At the double offer the parity
plan certifies all groups that actually fit, although 51 individual
packets remain uncertified. The adaptive pair adds 24 packet admissions
at the original offer and zero complete-group admissions at either
offer. Its 399 sign bits count only the disclosed parities. The ranking
search itself considers up to six pairs per offending four-term stencil,
and the sign and magnitude reads may have their own readiness and bank
costs. These outcomes do not justify adding that search to an array
feeder on the basis of packet admission alone.

At INT4, the original offer covers 44, 58, and 448 packets with
magnitudes, one pair, and exact ranges. The double offer covers all
packets in 11, 11, and 17 groups with those plans. The complete-group
limit remains even when many more individual packets pass.

## Error after the common convolution

Relative RMS below pools the squared numerator and reference energies
over the retained groups. Each path uses its own admissible per-packet
step. ReLU and disjoint horizontal differences are diagnostic vector
continuations. They are applied to each output and to the same exact
spatial reference.

| INT8 plan | Spatial error | After ReLU | After ReLU and horizontal difference |
| --- | ---: | ---: | ---: |
| Implicit im2col | 3.220% | 2.231% | 3.972% |
| Winograd, exact covering | 2.514% | 1.969% | 3.511% |
| Winograd, magnitudes | 8.871% | 5.139% | 9.520% |
| Winograd, one adaptive pair | 8.910% | 4.990% | 8.879% |
| Winograd, parity classes | 4.536% | 3.418% | 6.135% |

The one-pair plan slightly increases pooled spatial error and decreases
error after the horizontal difference. Finite convolution output errors
can combine with either sign even when a tighter peak reduces the
required scale. At INT4 the exact Winograd relative RMS after the same
receiver is 42.799% versus 57.663% for im2col; using the magnitude
bound for Winograd increases it to 94.862%. These are diagnostic results
with synthetic filters and exact accumulation. Real model quality,
hardware-compliant rounding and actual energy need their own paired
verification.

## Verification

The [source run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49944114229)
and [final run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49944438982)
agree on every shared prepared peak, scale, and output error vector.
The final replay independently exhausts all remaining component sign
reversals in 740 constructed observation cases and checks the energy
transfer inequalities on the captured tiles. It records all 32 input
groups and both integer formats, with family-specific ledgers. The
[archive index](index.json) binds the evidence to 13 exact source blobs
and both hosted logs.
