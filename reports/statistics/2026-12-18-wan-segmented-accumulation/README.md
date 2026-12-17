# Local accumulation of scaled partials on learned Wan weight panels

This replay uses the [matched Wan weight and input captures](../2026-12-17-learned-wan-rhs-scales)
from three decoder layers. Each retained tile contains four temporal
positions for one spatial stencil. Direct im2col and temporal Winograd
$F(2,3)$ both produce two temporal outputs, in two N128 panels. The
same 32-channel groups of source activations use the covering INT4
quantizer from the earlier replay. Direct weights keep their archived
W8 representations, and Winograd weights keep a fixed rounded W8
layout. There are no weight recoding changes between input rows.

## Numerical contract

Each group computes an exact integer dot and uses a binary exponent
formed from the activation and weight headers. A Winograd activation
transform can exceed the original INT4 range, so that group keeps its
exact integer codes at a wider width. Of 6,912 Winograd groups, 518
require more than four bits on the activation side. Of 10,368 im2col
groups, zero require more than four bits. Groups have 32 entries and
the largest observed absolute prepared activation code is bounded by
14. A dot's integer magnitude is therefore at most $32\cdot14\cdot127$.

After exact scaling, the replay compares flat serial FP32 addition,
serial accumulation within a contraction before the spatial or
temporal combination, and balanced FP32 addition. Addition uses
round-to-nearest-even. Exact accumulated results match the independent
integer spatial references for both weight representations. All three
FP32 orders agree exactly with their corresponding exact result on
all 12,288 scalar outputs per route. The difference remains zero after
the common 256-channel pre-affine normalization. This comparison
isolates reduction arithmetic. Source quantization and preparation
of the rounded Winograd weights have the errors reported separately
in the matched study. A cancellation control with partials $2^{24},1$,
and $-2^{24}$ verifies that exact individual partials can produce
different answers when added in a different order.

## How many bits suffice for local state?

Take a fixed binary lattice for each output lane using the least
exponent among its partials. The observed width is the smallest signed
two's-complement width that contains each realized prefix. An order-independent
certificate multiplies each prepared group's peak activation code by
the sum of absolute weight codes in that output lane, aligns the resulting
bounds to the lattice, and adds them. The format-only certificate uses
the group length times the allowed maximum weight in place of weight
magnitudes. A panel-wide grid uses the least exponent across all 128
lanes. All widths in the table are signed integer widths. Within these
ranges, the certificate with learned weight magnitudes proves exact
FP32 addition for any association on the captured prepared groups.

| Route | Observed signed width across panels | Certified, per-lane grid | Certified, one panel grid | Format bound, per-lane grid |
| --- | ---: | ---: | ---: | ---: |
| Im2col | 16–18 | 20–22 | 21–23 | 24–26 |
| Winograd | 17–19 | 21–23 | 23–24 | 25–26 |

For Winograd a separate certificate uses raw source maxima before the
input transform. The same source coordinate can occur in multiple
transformed partials. At each prefix, accumulate its signed weights
first, then multiply the absolute coefficient by the source bound.
The sum of these products is the exact worst-case prefix magnitude
over the independent signed box specified by the source maxima. This
certificate uses ranges per channel group, spatial tap and source
frame. It avoids transforming the activation values in the observer.
It needs precomputed weight-specific information and does not model
the cost of making that information available at the deciding stage.

The bound is verified against every Winograd prefix in both plane-major
and group-major order. Both orders give the same width histogram across
96 panels. There are 11 panels at 21 bits, 64 at 22 bits, and 21 at 23
bits, with a separate lattice per lane. The uncompressed set of prefix
weight summaries has 442,368 entries per layer across its two output
panels, both temporal destinations, all taps, phases, groups and source
frames. A hardware comparison should account for this storage, or for
the cost of deriving a more compact bound. The simpler prepared-group
certificate already gives at most 24 bits on one grid per panel in
this corpus.

## Result-return demand

A local per-destination accumulator can retire one final N128 FP32
vector of 512 B per temporal output and panel. If each group were
instead exported as a separate N128 FP32 vector, one input tile and
panel would emit 432 direct or 288 Winograd return vectors before
the later sums. A stage that retires only complete contractions would
first emit 54 direct or 36 Winograd vectors. The final output of either
route consists of two vectors per tile and panel. These are counts
across a chosen boundary. They do not predict the bank or vector-unit
service needed to keep the accumulators local. There are no measured
timings, energy figures or full-model results in this replay.

## Evidence

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50157485331)
passes 27 controls and checks 24 learned tiles. An initial run rejected
an exact reference on a finer declared lattice. The corrected grid
conversion checks divisibility before moving to the simulation grid.
The first successful run and the final run agree on every shared
arithmetic and width counter. The [manifest](index.json) freezes all
20 code and capture objects and the three original logs.
