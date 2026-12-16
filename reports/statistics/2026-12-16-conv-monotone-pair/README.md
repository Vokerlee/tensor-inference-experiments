# Monotone pair receivers for im2col and Winograd

The [receiving-energy study](../2026-12-16-conv-receiver-energy/README.md)
supplies matched hardware implicit im2col and Winograd F(2,3) paths.
The replay keeps the captured SANA/LTX spatial tiles, deterministic
positive and signed filters, native INT4 and INT8 rounding,
wide reference and packet prefix order. The receiver applies
ReLU separately at two adjacent spatial sites and then takes
their contrast or sum. Ordinary and shifted ReLU give two
reference preactivation profiles. Both profiles supply those
preactivations to the certificate.

A native Winograd packet contributes one scalar error per
output channel. Its inverse maps that scalar onto a pair in
one of four directions: the first site, the second site, their
common direction, or their opposite direction. Independent
packet energy bounds project to independent scalar intervals
in those directions. Their Minkowski sum gives the pair domain.
Outward integer rounding of the scalar radii produces a safe
domain. The im2col comparison rounds each native tap packet
independently, yielding the two spatial axes only. A
shared-source control preserves a common rounding error across
im2col window copies and uses safe directional bounds for
that more general domain.

For contrast after ReLU, the receiver is increasing in the
first error and decreasing in the second. Its extrema over
the native Winograd pair domain are already determined by
the marginal box and the bound on the error difference.
Any point in the box plus difference strip is dominated
in the maximizing order by a point obtained by maximizing
the two axial components and the antidiagonal, then
choosing the common-direction coordinate. The proof for
the sum uses the box and sum strip and holds the
antidiagonal coordinate free. The argument applies to
monotone functions of the corresponding sign pattern.
The implementation evaluates the piecewise-linear ReLU
readout on the boundary of these domains. An independent
directional audit checks the exact extrema of the rounded
native domain and safely checks the shared-source control.

## Precision admission and interface traffic

The replay compares 128 matched captured-input and filter
cases, with 290,816 pair/receiver checks across packet prefixes
and 4,050 independent planar fixtures. The 64 eight-bit cases
give the following totals of admitted narrow prefix lengths
at tolerance 1/32 of the pre-bias reference amplitude.

| Path and readout | Marginal box | Relevant strip |
| --- | ---: | ---: |
| Native im2col, ordinary ReLU contrast | 1,029 | 1,029 |
| Winograd, ordinary ReLU contrast | 399 | 443 |
| Winograd, ordinary ReLU sum | 399 | 464 |
| Winograd, shifted ReLU sum | 224 | 300 |
| Shared source, ordinary ReLU contrast | 484 | 543 |

The native strip expands the Winograd contrast prefix in 20
of those 64 ordinary ReLU cases. The controls have different
packet families and total lengths. Prefix totals compare
certificates within a path. They do not measure throughput.

One admitted K256 narrow packet replaces two K128 wide issues.
Count 256 bytes per LHS issue, with K accumulation inside the
matrix service. For native direct convolution count four
completed 512-byte spatial vectors. For external-inverse
Winograd count sixteen completed 512-byte plane vectors.
Among the ordinary ReLU contrast cases at tolerance 1/32, the
relative preference of these two partial byte ledgers changes
strictly in three cases. For the representative positive-filter
LTX-128/9 tile with source key suffix (0, 1, 2, 2, 768, 256),
the direct prefix is 27 and Winograd grows from 9 to 13.
Direct uses 45 issues and 13,568 bytes. Winograd moves from
23 issues and 14,080 bytes to 19 issues and 13,056 bytes.
These are interface totals under external reconstruction.
The ledger leaves out transformed weight service, bank
effects, observation costs and time.

## Finite service replay

The three INT8 ordinary-contrast tiles with a strict external
interface crossover are each repeated four times under the
earlier convolution event model. The replay uses the same
source read service, finite argument and result credits, cast
pipeline, shared token link and external or local inverse.
The end operation takes two spatial results and accounts for
the ReLU and contrast at four model ticks. Receiver
observations are supplied before selection. Each case takes
the largest admitted prefix for each certificate and path.
The timing sweep uses two service profiles and two lending
calendars. An independent token replay verifies 72 finite
timelines and all their storage reservations.

The timing winner does not reverse in any of these tested
profiles. Winograd finishes earlier with either certificate
and either placement. For the representative LTX tile on
the FFFFR calendar and fast preparation profile, direct takes
998 ticks with both certificates. External inverse moves
from 565 to 529 ticks and local inverse from 542 to 512.
With slower preparation on the same calendar, external
takes 654 ticks with either certificate while local moves
from 636 to 642. Adding narrower packets changes the
conversion dependencies as well as matrix issue count.
These are the times of the largest admitted prefix under
each policy. When minimizing time over all admissible
prefixes, the tighter certificate preserves the earlier
prefix as an option.

The [geometry-only run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49845764439)
and [expanded service audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49846512325)
preserve both experiments. The [archive index](index.json)
binds the captured inputs, code, hosted log and retained
records. All timings refer to the declared architecture
model and synthetic weight controls. Actual bank mapping,
receiver observation service, task accuracy and physical
energy remain separate measurements.
