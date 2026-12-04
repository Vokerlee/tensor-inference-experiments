# Concrete spatial source packing and K-major access

## Result

The [spatial precision study](2026-12-04-spatial-precision.md) counted ideal
codes/scales/modes. A concrete bounded format retains less of that advantage:
Haar `energy-t4` needs614.807MB across the same100 inputs, versus651.590MB for
continuous dense POT6, a5.645% reduction. Rewalking uncached headers/directory
for each K group raises it to624.158MB, leaving4.210%. These are declared
storage/read inventories, not measured SRAM accesses, cycles or energy.

Actual encoding/decoding of one saved native source also succeeds:602,112
coefficient values are numerically identical, and all nonzero FP32 values
preserve their bits.37,940 negative-zero signs are erased by integer coding.
Full-model byte counts below use saved modes/geometry; the100 hidden source
tensors were not newly encoded or run through a packed model.

## Format and traversal

External geometry supplies the spatial row count and channel width. Each
bounded packet has a64B-aligned2-bit row-mode header:0/4/6/8 for each row in
fixed spatial order. Then come independently64B-aligned K256 strips. Each strip
stores int16 effective POT exponents for retained rows, followed by packed
signed two's-complement row codes. Only final byte padding within a row and
whole-strip burst padding are inserted; no per-row64B padding. Real channel
tails are encoded at their valid length and can be zero-filled at the receiver.

Fine8 codes are remapped with RNE and asymmetric signed4/6 clipping, exactly as
the integer energy controller. A retained b-bit row stores effective exponent
e+8-b, where e is its fine8 exponent. Zero rows have neither codes nor scales.
The header mode is shared across K groups; it determines row offsets and strip
lengths. The packet format rejects unsupported exponents and uint32 arenas
larger than its explicit byte-address range.

A separate little-endian uint32 directory holds packet offsets plus an end
sentinel. Full K-strip strides are computable from row widths, including a
short final K group. This allows K-major traversal across spatial packets:
visit the same channel-weight group for many packets before advancing K.
No dynamic weight-coordinate gather is introduced by this M-axis format.
Real incomplete spatial edge rows use separate continuous dense8 group streams.

The profiler implements both cached and uncached header walks. With retention,
each mode header/directory is loaded once; valid metadata occupy at most1572B
per layer here, before cache-entry/stride/lookup machinery. Stored mode headers
are still64B each even if only four bytes enter the cache. Without retention,
all headers and the directory are reread for every K group. Neither policy is
asserted to match a particular existing device's banks or cache behavior.

## Full100-mode inventories

MB means decimal10^6 bytes, summed across all100 inputs and18 projections.
Every adaptive case has81,900 spatial packets and213,900 K strips. The dense
baseline uses continuous K-major codes/scales with one burst rounding per
group stream, no adaptive modes or packet directory.

| Policy | Stored/cached-read MB | Uncached K-walk MB | Difference from dense POT6, cached |
|---|---:|---:|---:|
| Continuous POT8 |866.093|866.093|+32.920%|
| Continuous POT6 |651.590|651.590|0%|
| Continuous POT4 |437.088|437.088|-32.920%|
| Haar energy-t8 |782.453|791.803|+20.084%|
| Haar energy-t6 |705.637|714.988|+8.295%|
| Haar energy-t4 |614.807|624.158|-5.645%|
| Identity energy-t6 |773.726|783.076|+18.744%|
| Identity energy-t4 |723.077|732.428|+10.971%|

For Haar t4, coefficient strips account for505,713,088B, mode headers5,241,600B,
directory403,200B and real dense8 edge streams103,449,600B. Edges are significant;
they are preserved rather than zero-padded away. The original ideal compatible
code/metadata count was601,524,552B; concrete padding/directory/header choices
cost an additional13,282,936B.

Inherited classification remains80correct/94native agreements for Haar t4,
versus81/96 for POT6. Haar t6 has81/97 and removes3.152% whole-model mathematical
MACs but stores more than POT6. Fixed LL8/detail4 arbitrary-linear coding has
a smaller ideal representation and no row elision. It requires FP32 scales,
not this packet's int16 POT encoding. No variant dominates every quality,
storage and compute axis; these100 examples do not establish population quality.

## Actual source validation and remaining pipeline costs

The one native28x28x768 source yields49 complete4x4 blocks. Its actual arena is
478,528B plus200 valid directory bytes (256B aligned). The independent auditor
reconstructs533,760 retained signed codes, checks RNE/clipping and effective
exponents without importing producer code, and validates all602,112 coefficient
values. It also checks canonical unused bits, header/strip padding and every
saved-mode ledger. Equality of real-valued zero and signed-zero bit identity
are deliberately reported separately.

This wire result does not price the causal encoder. Current maxima must be
known before encoding; the whole-block budget needs all K-group statistics
before row modes are final. Buffering fine8 provisional codes, rereading them
for packing, range/transform/observer lanes and double buffering remain costs.
The largest tested4x4 raw FP32 source block alone is196,608B; provisional codes,
statistics and concurrent RHS/consumer state are additional. Producer placement
is necessary to save an earlier raw write.

K-major traversal also retains partial outputs for many spatial packets until
the terminal K group. An8KiB4x4/N128 inverse block is only local epilogue space,
not the complete partial-state working set. Its expansion must still deliver
all dense128-FP32 output vectors. The earlier conditional fused/materialized/
PE-local result-path alternatives remain essential; packing does not remove
their inverse arithmetic, bandwidth, residency or weight-programming costs.

The useful outcome is a bounded format with a surviving source-storage tradeoff,
not a validated accelerator improvement. A realizable output/inverse schedule,
encoder/decoder service and strong PE-local/fused baselines are the next
hardware gate. Broader/model-diverse quality evidence is also still missing.
The [complete two-report capsule](statistics/2026-12-04-spatial-source-packets/README.md)
preserves actual bytes, parent/source hashes,9000 per-call costs, independent
audit and logs; no new model/data download or GPU measurement was required.
