# Lossless partial-vector storage with explicit rescale ordering

A sequential INT16/INT24 container preserves the sampled integer arithmetic
while reducing packed bytes by 31.31% against fixed INT24. Independent 64-byte
alignment per vector reduces this advantage to 15.43%. These are storage
inventories, not demonstrated physical transfers or energy savings.

## Reference and scope

The retained parent uses four receiving projections in the LTX-Video 0.9.7
transformer: self-attention output and FFN output projections in the first and
last blocks. Three sampled denoising invocations and four rows per call give
12 calls. The receivers use (K, N)=(4096, 4096) and (16384, 4096)
respectively; `ff.net.2` contracts the FFN hidden dimension. RNE and one stochastic-rounding variant are two arithmetic controls,
not independent media or model samples. These transformer results are separate
from the decoder's Winograd geometry.

Each proposed INT8 dot reduces at most 256 symmetric codes in [-127, 127].
Its magnitude is at most 256×127² < 2²², requiring at most 23 signed bits.
Fixed INT24 is therefore a stronger baseline than raw INT32. Current source
POT scales are shared within a row/K group; prepared weight POT scales are
shared within a K/N128 panel. This gives one combined exponent per partial
vector. The reference already defines rescaling and ascending-K FP32 sums;
it is not a certificate for every GPU or target accumulator.

## Implemented format and exact checks

The sequential stream has a 10-byte geometry header. Each vector stores a
one-byte zero/16/24-bit tag and a two-byte exponent, followed by little-endian
signed values. Decoder allocation is bounded before output allocation. There
is no random-access index or physical bank implementation. Packet hashes are
reported outside the codec; the format itself contains no checksum.

Tests exhaust every INT16 value and cover signed INT24 boundaries, random
vectors, malformed/truncated/trailing data and a large zero-run allocation
attack. The numerical replay verifies all 15,728,640 integers in 122,880 N128
vectors, each FP32 rescaled partial, ascending-K sums and BF16 bias stores.
No output matrix multiplication chooses or validates a runtime format.

|Inventory, both rounding controls|Bytes|Reduction against fixed INT24|
|---|---:|---:|
|Fixed INT32/FP32 payload|62,914,560|—|
|Fixed INT24 payload|47,185,920|0%|
|Implemented stream, including tags/exponents/headers|32,411,888|31.310%|
|Separate 64-byte-aligned vector containers|39,907,328|15.425%|

The fixed INT24 baseline omits its own exponent metadata, conservatively
favoring that baseline. The alignment scenario counts vector-level tags and
exponents; the stream-wide geometry header is separate. About 96.28% of
vectors fit INT16, but per-call fractions range from about 76.46% to 99.94%.
No vector is all zero. Exact width histograms and every selected class remain
available; averages should not replace the operator differences.

## Applicability and stronger baselines

A numerical oracle materializing K partials does not prove a required hardware
spill. First compare internal K retention, accumulation as partials arrive,
and fused inverse/output processing. A partial consumed directly by an adder
may never need compressed SRAM storage. Compressing a final FP32 accumulator
is a different numerical problem from storing its unscaled integer inputs.

The declared 128-FP32 output port remains 512 bytes per emitted vector. A
codec after that port changes downstream storage only; reducing port traffic
needs a different physical interface or an upstream encoder. Per-vector
512-byte allocation can erase savings. Continuous packing, bank/lane access,
FIFO carry, indexes, reader throughput and codec cost require an actual
schedule. Wide vectors plus metadata can also expand against fixed INT24.

The tested common exponent does not cover arbitrary per-column or general
linear scales automatically. A possible extension retains current source
scale plus a prepared weight-scale table and reconstructs the original
multiply order at decode; this requires separate implementation and checks.
Lossless width packing itself is known. Compare [DPRed](https://arxiv.org/abs/1804.06732v3),
[HBQ](https://arxiv.org/abs/2609.00450v1),
[APSQ](https://arxiv.org/abs/2505.03748v1) and
[PsumQuant](https://proceedings.mlr.press/v306/hwang26a.html) at their actual
arithmetic, lifetime and preparation boundaries. This result is an enabling
storage component, not a new established energy optimization.

## Reproduction

[Complete parent and replay evidence](statistics/2026-12-04-integer-partial-codec/README.md)
preserve the original independent integer-arithmetic audit and source artifacts.
[A second in-place replay](statistics/2026-12-04-integer-partial-codec-recheck/README.md)
reads the compressed public capsule without restoring its large arrays and
matches every original case, packed hash and total. No checkpoint download,
GPU execution or new full-model generation was performed.
