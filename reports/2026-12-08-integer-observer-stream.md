# Exact error statistics need a priced pipeline, not general multipliers

The existing fine8 norm and clipped4/6 error observer can be evaluated exactly
using small lookup/remainder fields. A finite prepared-code model sustains one
source-word read per service opportunity with enough feedback contexts and
tagged reuse. A weaker wait-for-final-write schedule can substantially understate
this known baseline. Neither result establishes full-encoder throughput or energy.

## Numerical contract

For a symmetric fine code q in[-127,127], the three fields are q² and the squared
changes caused by the existing signed4/signed6 power-of-two coarse mappings.
The norm uses a128-entry14-bit table indexed by abs(q). Away from positive
clipping, squared nearest-grid error is the square of the smaller residue
distance to a multiple of16 or4. Squared half-ties are equal on either side;
this does not remove tie parity from the actual emitted RNE codes.

Positive clipping is essential: signed4 q≥120 uses(q−112)², and signed6 q=127
uses9. For q=−127 the errors are1/1; for q=127 they are225/9. An absolute-value
error table would therefore be wrong. The decomposed logical tables contain
128×14+16×7+8×8+4×3=1,980 bits per independent lookup lane. The simple joint
256×26-bit control uses6,656 bits. These are bit-packed logical contents; Python
arrays use ordinary integer storage, and hardware replication/addressing/muxes
are additional.

Across K≤256, the three nonnegative sums fit22/16/12 bits, respectively. All255
codes match the original RNE/clipping reference. One old native source with
shape49×16×768 supplies602,112 checked codes,18,816 checked32-value cells and
2,352 checkedK256 summaries. Every statistic matches exactly. Virtual tail zeros
have zero fields; avoiding their lookups does not prove physical clock gating.
The original observer and quantizer defaults remain unchanged.

## Concrete finite service contract

The source bank holds every supplied group in a fixed256-byte slot. One port
reads an L-byte word per opportunity for L=16/32/64/128 parallel lookup lanes.
A balanced, fully pipelined three-field tree feeds three pipelined accumulator
adders. Their latency is1/2/4 opportunities; lookup latency is1. Each of1/2/4/8/16
contexts owns a group's accumulator/descriptor state. Round-robin scheduling
checks feedback readiness. The register bank has one read and one write; the
same-tick forwarding alternative is explicitly varied.

The conservative control waits until a group's last write before reassigning
its context. The stronger known control reassigns it after the last issue:
the next first partial initializes without reading old state, while operations
already in flight retain their group identity. Their reads/writes remain in
order. Additional group tags are charged through the tree/accumulator pipeline.
An independent symbolic audit checks every read's group and accumulated prefix;
it also checks same-tick forwarding and every final group completion.

The summary port writes one9-byte padded field slot per opportunity. Only50
field bits are populated here; the existing2-byte exponent sidecar remains
unchanged and unread. Exponent fetch/alignment and combined-record packing are
outside. Descriptors are supplied prepared; descriptor access/setup, arbitration,
address generation and clock/control logic are not implemented or mapped.

All groups are addressable from the prepared source bank. Reordering those
reads is not automatically compatible with producer raster order or receiving
K-major reuse. Source preparation/refill and downstream decisions are not free
parts of this schedule: they are explicitly excluded.

## Measured model results and retained unfavorable controls

The table uses the same2,352 native groups, four contexts, adder latency4 and
same-tick forwarding. Entries are completion times in **abstract service
opportunities**, not CUDA time or hardware clocks. Source word reads total
602,112 bytes in each row; no additional receiving matrix product is performed.

|Lookup lanes|Wait-for-final-write|Tagged reuse|Tagged idle before last issue|Logical lookup contents per lane set|
|---|---:|---:|---:|---:|
|16|47,631|37,652|0|31,680 bits|
|32|31,167|18,840|0|63,360 bits|
|64|24,111|9,436|0|126,720 bits|
|128|21,759|4,736|0|253,440 bits|

For the128-lane tagged row,4,704 reads are issued in consecutive opportunities,
followed by pipeline drain. The listed graph has381 tree adders plus three
accumulator adders,200 accumulator-state bits and396 additional group-tag bits;
lookup/reduction pipeline fields, context descriptors and remaining listed
registers are retained separately in the full evidence. This is not a total
area count. The declared source/exponent/summary arenas reserve602,112/4,704/
21,168 bytes simultaneously; joint argument-memory/weights fit is not proved.

Across the tested full-group cases with forwarding, the smallest tested
context count with no internal idle is1/2/4 for adder latency1/2/4, at every
tested lane width. Tail cases, absent forwarding, fewer contexts and the
conservative schedule remain in the full grid. No general optimality or
universal no-stall theorem is claimed from those cases.

## Consequence for the broader adaptive path

The earlier [source-demand study](2026-12-08-spatial-source-envelopes.md) already
shows that source placement can hide matrix savings. The current result adds
an exact, bounded implementation baseline for one missing component. Counting
three squared fields does not justify charging three general multipliers, or
rejecting the policy merely because its software observer uses squares.

Conversely, no prepared-code result establishes a live pipeline win. Range
measurement, fine-code generation, buffering until all-K decisions, source
transforms, exponent alignment, selection, packed writes/reads and inverse
execution remain consequential. The earlier
[materialized-source ledger](2026-12-04-spatial-joint-source-costs.md) still charges
its extra fine-code staging. Exact statistic equality justifies retaining the
same decisions only when the same source codes, exponents, controller and
arithmetic are used. No new whole-network quality or BF16-source result was run.

The [capsule](statistics/2026-12-08-integer-observer-stream/README.md) preserves
both campaigns and independent audits. The final480-profile grid covers
4,241,400 read events; all240 old conservative profiles remain unchanged.
All81 focused tests pass, including seven deliberately damaged trace/resource/
prefix cases. Peak scientific memory is140,234,752 bytes, with no high/max/OOM
events and no model downloads. These are reusable known baselines, not an
established new dissertation algorithm or physical energy advantage.
