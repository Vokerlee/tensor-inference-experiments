# Delayed normalization before a learned matrix readout

This experiment imposes pre-affine centered normalization before two
complete frozen ConvNeXtV2 matrix banks. The contraction uses the captured
K768/N128 weights and matching signed inputs. The K192/N768 expansion uses
trained weights with the first 192 lanes of the same captured contraction
inputs as a shape control. This pairing and the imposed normalization do
not identify the original fc1 execution. Group counts are 1, 3 and 6 for
the contraction and 1 and 3 for the expansion.

## Arithmetic and state

For one group, exact real arithmetic gives
`W((x - mean) / std) = (W x - mean * (W 1)) / std`. The exact
identity is checked on the decoded dyadic matrix. The numerical test
uses an exact numerator and a 52-bit rounded reference root quotient.
The wait path rounds the normalized inputs to BF16, or uses a covering
power-of-two INT8 packet after that boundary. The early path multiplies
the original BF16 data and applies the mean and reciprocal standard
deviation on the output. Additional finite placement controls anchor the
BF16 input at the first available value, apply INT8 directly to the raw
packet, or encode the INT8 residual from a packet midpoint. Centering
uses a common supplied original statistic in these numerical cases.
The packet-midpoint control needs descriptors for each matrix packet's
weight sum. Its offset contribution is corrected before final rounding.
The finite model uses epsilon `2^-16`, FP32-rounded local matrix
accumulations and FP32 epilogue boundaries. It does not claim a native roundoff path.

Under freely selectable independent delayed group gains, a linear
summary of unrestricted real input must support the row space of every
group-restricted linear map. Disjoint groups give the sum of their ranks.
One common gain uses the rank of the whole operator. Centered groups
provide a known additional null direction. A finite-field rank lower
bound and dimensional upper bound certify each exact rank reported as
an equality. These are logical dimensions, with no finite-precision
encoding, nonlinear summary or inference-quality claim.

## Calendar

At each row and group, logical K panels arrive with a fixed cadence.
Moment metadata becomes available after a specified lag, either when its
own group closes or after the row. The next matrix uses fixed K128/N128
issues, 256-byte BF16 inputs per issue, and 512-byte FP32 output tiles.
Weight residency is held fixed. One vector service, one matrix issue
port and one return service are priced. Waiting stores each raw input
until its scale becomes available and then sends a normalized tile to
the matrix. Early output tiles instead keep projected partials until
the affine epilogue. A mixed calendar assigns the first few output tiles
to the early route and normalizes inputs for the remaining ones. In every
case the partials that still need other groups retain storage until they
are merged. Groupwise early output also pays group return traffic and
FP32 weight-sum metadata. The shape, issue count and buffer model are
matched for all BF16 placements. The INT8 coordinates and anchoring
variants are separate arithmetic diagnostics.

The shared capacity check uses the simultaneous raw, normalized and
accumulator occupancies of a fixed scheduled witness. It also exposes
activation and accumulator peaks separately. The producer's cadence is
fixed, and the calendar does not search arbitrary backpressure or kernel
schedules. Model ticks and bytes support comparison of placement costs
under the stated ports. The experiment has no physical timing, energy,
or whole-network quality measurement.

## Results

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49900914335)
checks 40 captured-input/bank/group arithmetic cases and 576 calendar
profiles. Both the contraction and expansion reuse the same eight source
positions. The learned dyadic rank certificates include these examples:

| Receiver | Independent groups | Exact logical summary rank | With the local centering projection folded in |
| --- | ---: | ---: | ---: |
| K768/N128 contraction | 1 | 128 | 128 |
| K768/N128 contraction | 3 | 384 | 384 |
| K768/N128 contraction | 6 | 768 | 762 |
| K192/N768 expansion | 1 | 192 | 191 |
| K192/N768 expansion | 3 | 192 | 189 |

With 16 KiB of shared live capacity and the weight-sum descriptor charged
on the return port, the uniform-scale contraction completes earlier and
uses less peak storage in all 36 tested profiles. At 1 KiB, 23 early
calendars fit and none of the waiting calendars fit. For three scales,
the earlier full projection count at 16 KiB is 44 of 72 with resident
descriptors and 30 of 72 on the shared port. For six scales the count falls
from 30 to 19. These counts compare the explicit finite calendars.

For the three-group expansion at 16 KiB and with shared descriptor service,
47 of 72 profiles require a mixed placement to achieve the earliest
modeled result and five full-early placements beat waiting. For one
four-row witness with source gap four, moment lag four and one-tick
epilogue, the group-local publication policy finishes in 78 ticks at
4,608 bytes when waiting and 75 at 7,424 bytes when launching two of six
output tiles early. Launching all six uses 20,992 bytes and finishes in
146 ticks. These times count occupied return service in addition to
matrix and vector tasks.

The worst relative output discrepancy of the early BF16 reference path
is below `9.7e-8` of the exact output peak with a one-unit floor. The
wait path's BF16 cast after normalization gives errors up to `2.25e-3`
under the same metric. This compares placements with different rounding
boundaries. Among the INT8 variants, a packet midpoint improves the
median relative error over unanchored early coding for every bank and
group count. It can worsen the maximum, and requires one row-sum descriptor
for each packet in the arithmetic. In the controlled DC-shift example the
unanchored early INT8 output changes while the midpoint-anchored output
is invariant. No INT8 throughput is inferred from the BF16 calendars.

The [archive index](index.json) binds all five hosted logs. The first two
attempts caught control setup errors. The third exposed an incorrect
activation-unit factor on the early path. The correction removes that
factor after the normalized denominator has already canceled the
activation unit. The fourth run adds an independent decimal unit check.
The final run reproduces those arithmetic cases and resident-descriptor
calendars and adds the shared return-port price.
