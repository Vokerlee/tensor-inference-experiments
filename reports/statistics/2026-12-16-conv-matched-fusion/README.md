# Matched fused im2col and pruned Winograd contrast

The two paths compute the same observable: the horizontal difference
of adjacent outputs of a valid 3×3 convolution. The direct path fuses
each adjacent window pair into a 3×4 stencil and packs that stencil
with implicit im2col. The Winograd path retains the twelve live
F(2,3) transform planes and fuses its inverse into the same
two-output receiver. This gives the direct path the same opportunity
to remove an unnecessary intermediate as the
[earlier Winograd pruning experiment](../2026-12-16-conv-fused-contrast/README.md).

The numeric replay crops the channel dimension of eight saved
activation tiles from positive SANA/4 and signed LTX-128/9.
The dense filters are the same deterministic synthetic construction.
An independent audit reconstructs the spatial weights, the
common-source quantizer and the Winograd transforms. It compares
the exact fused direct, pruned Winograd and spatial reference
values. It also checks a separate binary32 rounding boundary at
the spatial outputs and a constructed shared-source rounding case.

## Modeled resource comparison

The timed sweep uses the wide K128 interface and seven input
channel counts. It holds the raw acquisition time, rate profiles,
credit limits and link calendars fixed within each paired
comparison. Direct packing may cross tap boundaries but not the
two scalar output queries. Winograd uses separate coordinates.
A partially occupied terminal packet pays only for its nonempty
K128 chunks. The output remains padded to the modeled N128 vector
width for transfer. Both paths deliver two observed outputs.
The model charges Winograd preparation and its sixteen inverse
vector operations. A separate direct window packer rate is
not inferred from these counts; direct source gathering is
covered by the declared acquisition and feed service.

The period lower bound combines the relaxed periodic cycle bound
and shared-link work. An audited repeating schedule under the
lending calendar supplies the upper bound. Strict comparisons
require one attainable period to beat the other path's lower bound.

## Throughput crossover

Each cell compares eight settings, sweeping two preparation-rate
profiles, two result budgets and two lending calendars.

| Input channels | Fused direct vs external Winograd | Fused direct vs local Winograd |
| ---: | --- | --- |
| 32 | Direct faster in 8 | Direct faster in 8 |
| 64 | Direct faster in 8 | Direct faster in 8 |
| 96 | Direct faster in 4, equal in 4 | Direct faster in 4, Winograd faster in 4 |
| 128, 160, 192, 256 | Winograd faster in 8 at each width | Winograd faster in 8 at each width |

With K128 issue width and C64, both paths use twelve matrix
issues per tile. The direct period is 192 model ticks per four
tiles. At the faster preparation rate and 10,240-byte result
capacity, the external and local Winograd periods are 288 and
196. At C96 the direct path uses eighteen issues to Winograd's
twelve. Direct still reaches 288 ticks, tying the faster external
placement and beating the slower external placement whose lower
bound is 292. Fast local Winograd reaches 196 ticks. Thus even a
strict reduction in matrix issues does not establish a throughput
advantage across inverse placements.

Both variants use the nominal same-width issue rules on exact-lattice
operands for this comparison. The modeled times are not assertions
that the spatial fusion and inverse are bitwise identical on a native
floating-point implementation. Isolated binary32 rounding of the
spatial outputs changes up to five of 64 observed fused contrast lanes
in the tested channel settings. The constructed common-source
example gives zero after a common quantizer and a contrast of
one-half if two copies are encoded at different legal steps.

## Shared source INT8 before preparation

A single covering power-of-two step encodes each full raw tile.
The two lowered paths reproduce exactly the same contrast on the
decoded common input in the integer-lattice replay. The observed
error against the unquantized reference is recorded separately from
eligibility for issuing a transformed plane at a given width.

| Channels | Winograd planes fitting symmetric INT8 / 96 | Observed contrasts within 1 / 64 of reference amplitude / 8 | Conditional narrow direct / mixed Winograd issues over 8 tiles |
| ---: | ---: | ---: | ---: |
| 32 | 90 | 4 | 32 / 96 |
| 64 | 89 | 5 | 48 / 96 |
| 96 | 94 | 5 | 80 / 96 |
| 128 | 94 | 4 | 96 / 96 |
| 160 | 94 | 2 | 128 / 98 |
| 192 | 94 | 2 | 144 / 98 |
| 256 | 93 | 3 | 192 / 99 |

Direct gathers the already encoded source codes. Winograd's exact
activation transform mixes four signed codes per plane component.
The issue-count column charges one K256 issue per narrow Winograd
plane and the required K128 issues for an exact 16-bit fallback
on the other planes. This column is a conditional count, separate
from the wide schedules and the realized tolerance outcomes.
All transformed integer significands fit BF16 exactly in these
samples, although the integer format check does not validate
accumulation, the exponent range of every deployed scale, or
support for the fallback path in hardware. A general INT8 input
does not ensure this headroom: four signed contributions
127 + 127 + 127 + 126 give 507, which needs more than eight
significant bits.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49810696117)
checks 56 numerical cases, 84 event graphs, 168 repeating schedules,
77,072 periodic dependency inequalities, and the separate-scale
counterexample. The [archive index](index.json) binds all inputs
and the implementation. These findings do not measure physical
cycles, energy, or accuracy on a full neural network.
