# BF16 pair escapes through hardware convolution preparation

The [exact source frames](../2026-12-16-bf16-common-lattice) preserve modular
integer pairs and BF16 escapes for the matched SANA and LTX spatial
captures. This experiment takes the exact header chosen to maximize
source-pair coverage, including cases where raw storage remains
smaller, and follows source use through valid im2col and Winograd
F(2,3) on the same 4×4 patches. LTX contributes spatial slices of
the corresponding Conv3D source. There are 120 sampled groups of
32 channels and four candidate integer widths, giving 480 cases.

For each direct tap or Winograd coordinate there is one captured
32-channel fragment. Repeated direct taps are counted at their
actual logical uses across the four output positions. These are
pre-quantization operand fragments. A fragment may be only part of
a physical K-width matrix input, and B+2 is a transform arithmetic
width for Winograd.

Three tests count native arithmetic at a common exponent. A source
pair test requires every input of a preparation lane to come from a
native pair. An individual source test admits a lane when all
needed scalars fit separately. An exact-result test includes
cancellation and checks signed B bits for direct and B+2 for
Winograd. Each Winograd coordinate combines four signed terms,
with at least one positive coefficient, so B+2 suffices when all
source terms are B-bit signed integers on the grid. A header can
also be selected from the exact fragment intervals, giving an
oracle upper bound for complete fragments with one common header.

## Results at 10 bits

| Source | Native source pairs | Winograd lanes, pair test | Winograd lanes, individual test | Winograd lanes, exact result | Complete direct / Winograd fragments at source header |
| --- | ---: | ---: | ---: | ---: | ---: |
| LTX | 54.57% | 18.13% | 24.22% | 48.87% | 544 / 2,880 and 0 / 1,280 |
| SANA | 55.82% | 29.07% | 36.88% | 62.29% | 67 / 1,440 and 0 / 640 |

The larger exact-result counts include lanes that fit because of
intermediate arithmetic, and allow for the wider transform range.
The audit separately finds 1,770 LTX and 1,114 SANA Winograd lanes
that return to the grid by cancellation of off-grid terms. This
says which results are exact on the grid. Detecting these cases
or calculating their corrections incurs work.

Changing the single common header to favor whole Winograd
fragments recovers only 2 of 1,280 LTX and 6 of 640 SANA fragments
at B10. At B12 the corresponding counts are 4 and 5 at the
source header, and 37 and 162 with the fragment header oracle.
The better header can vary by source and numerical objective.

## Smaller packets and independent headers

Each split packet inherits the exact lane intervals. A packet
passes at the source header when every interval contains that
header. With an independent header, the optimistic arithmetic
test only requires a nonempty intersection. No issue-packing
or additional header service is credited.

| Winograd at B10 | 8 lanes, source header | 8 lanes, independent | 16 lanes, independent | 32 lanes, independent |
| --- | ---: | ---: | ---: | ---: |
| LTX | 33 / 5,120 | 334 / 5,120 | 25 / 2,560 | 2 / 1,280 |
| SANA | 71 / 2,560 | 756 / 2,560 | 110 / 1,280 | 6 / 640 |

In this B10 grid, allowing each 32-lane coordinate its own
exponent adds no more completions than the group-level
fragment-optimized header. Narrower packets expose more native
opportunities if a representation and service contract can
support separate exponents. The potential gain must be compared
against scale metadata, packet alignment, quantizer reconstruction
and the actual K-width issue and retirement boundary.

The [hosted verifier](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49719499080)
reconstructs the separable transform in a distinct order. It
checks every case, fragment and packet count, validates
cancellation and interval selection, and rejects three corrupted
records. The initial hosted run with full fragments and the
extended run agree on every common field. The
[indexed archive](index.json) contains the detailed metrics.
