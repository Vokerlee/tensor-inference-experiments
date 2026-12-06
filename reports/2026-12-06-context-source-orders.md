# Source reuse must be compatible with receiving weight contexts

Compact producer storage can preserve source reuse under the actual receiving
order. The benefit is discontinuous near cache-capacity boundaries: fewer source
bytes can avoid repeated backing reads, rather than merely halve each read.
However, cache delivery remains substantial. These new inventories isolate that
interaction; they do not establish device throughput or energy savings.

## Matched problem and explicit alternatives

The [actual producer receiver](2026-12-06-joint-producer-winograd.md) processes
output panel, K group, transform column, transform coordinate, then all spatial
windows. Keeping the same weight context across windows limits programming
changes. The earlier [finite-window feeder](2026-12-05-finite-window-feeder.md)
channel-major control instead processes a source K group, window, then its
coordinates. Its source-read savings cannot automatically be combined with the
receiver's weight reuse.

The new sweep separates stored source packing from receiving K. Both BF16 raw
input transformed downstream and tagged producer INT8 use receiving K256.
Each coordinate needs four source taps. A coded source additionally acquires
[ZERO-aware common metadata](2026-12-06-producer-zero-headers.md) once per window/
K/panel, and reads each selected tap's own alignment exponent with its codes.
A K256 full coordinate therefore requests 1024 raw BF16 words or 520 coded
16-bit words. Common-header acquisition adds 32 metadata words per window/K.

Seventy-two cases cover 128, 512 and 1024 source channels, two source formats,
one/eight output panels, three associative cache sizes and both orders. Channel
counts are bound to recorded SANA, SDXL, LTX and Wan decoder shapes. The 6×6
spatial cohort and panel sweep are declared hypothetical configurations, not
whole layers or newly executed neural networks. In particular eight N128 panels
are a sweep setting, not a claim about every selected layer's output width.

## Capacity boundaries matter

Examples below fix eight N128 output panels and weight-context-first order.
Units are 16-bit source words, including coded metadata. Cache capacities count
data words; associative tags/replacement and physical ports are not implemented.

| C | Cache words | BF16 backing reads | Coded backing reads | BF16 / coded unique source words | Context actions for either format |
|---|---:|---:|---:|---:|---:|
|512|16,384|147,456|9360|18,432 / 9360|256|
|512|32,768|18,432|9360|18,432 / 9360|256|
|1024|16,384|294,912|148,752|36,864 /18,720|512|
|1024|32,768|294,912|18,720|36,864 /18,720|512|

At C512 with 16,384 cache words, the complete coded source fits while the raw
source does not. The 15.75× difference in this LRU backing-read count combines
narrower storage with avoided panel rereads. Increasing the raw cache to 32,768
words removes that amplification. This is a declared replacement-policy result,
not an unavoidable lower bound for all possible raw schedules.

Changing source order can save reads while spending weight-context changes.
At C512 with 4096 words, raw window-first reads 188,416 words versus 344,064 for
weight-context-first, but changes contexts 1024 times versus 256. Coded counts
are 74,880 versus 75,040: almost equal, with the same fourfold context penalty.
Current OnlineColumnScatter explicitly accepts only weight-context-first order;
a window-first receiving/inverse implementation and its arithmetic/state proof
would be required before treating that alternative as executable.

## Read-once storage is not free delivery

At C512 and eight panels, coded input requests 534,528 delivered words even when
backing reads are only 9360. Raw input requests 1,048,576 words. Increasing cache
capacity reduces misses, not these repeated deliveries to transformation.
At C1024 the corresponding totals are 1,069,056 and 2,097,152 words.

The report also retains abstract bus lower bounds and bounds conditional on
source-address modulo-128 banking. They do not prove a banked cache can place
all retained words, supply the data, update replacement state or overlap with
writes. No sum of these bounds is labeled a hardware cycle count. An explicit
cache mapping/service witness is the next gate, including lookup, tags, delivery
ports, staging and transform consumption.

## Evidence and implication for the research

An independent oracle derives tap support from the Winograd B matrix and
reconstructs the ordered request hashes. A bounded timestamp heap independently
checks associative LRU against the candidate's OrderedDict implementation.
All 49,896 requests and 34,729,344 word deliveries pass; thirteen focused tests
also cover tails and reject altered counts. The
[42 KB capsule](statistics/2026-12-06-context-source-orders/README.md) preserves
both reports, commands, logs and regenerable table selections.

Known [LoopTree](https://doi.org/10.1109/TCASAI.2024.3461716) already explores
retention/recomputation jointly. Joint exploration alone is not our novelty.
A useful candidate must additionally supply live numeric policy, valid receiving
arithmetic and charged service/state. This source-only gate does not include
all shared-ARG arenas, strong materialized-column/direct-convolution alternatives,
quantizer/transform costs or final-network quality. It exposes a concrete
capacity-sensitive interaction worth testing under those stronger constraints.
