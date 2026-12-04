# Direct linear queries from a nine-bit source

`scripts/linear_pair_storage.py` preserves direct nearest-even integer codes
for INT8 and exactly one declared lower width, using the same current group
maximum. The stored source contains an eight-bit fine code and one carry bit
per value, plus the exact maximum. It reconstructs the two integer queries;
it does not reconstruct the original floating-point source.

The supported source is finite FP32. Steps are upward FP32 conversions of
`maximum / integer_limit`, and their rounded values must remain normal and
finite. Zero groups use step one. Unsupported small ranges are rejected before
encoding; a caller must preserve another representation if that path is needed.
Rows contain whole groups of 32, 64, 128 or 256 values. No runtime calibration
or learned scale is used in this reference.

## Numerical contract

Let `f` be the original direct INT8 code in `[-127, 127]`, and let the chosen
coarse magnitude limit be `L = 2^(width-1)-1`, for widths 2–7. The constant base
table is defined by floor division:

`base(f) = floor((L * (2*f - 1) + 126) / 254)`.

Encoding computes both original queries and stores `carry = coarse - base(f)`.
The carry is always zero or one in the declared arithmetic domain. Decoding the
coarse integer needs a fixed table lookup and an integer addition. For INT4,
a table covering all 256 fine-byte patterns with four-bit entries has a logical
size of 128 bytes; the unused `-128` fine code is rejected.

The independent rational certificate in `scripts/linear_pair_audit.py` bounds
scale-ceiling error and both FP32 divisions. It checks every fine-code interval
against the constant table, independently of the candidate's integer formula.
The byte auditor extracts nine-bit fields directly from nine-byte/eight-value
groups, without importing the candidate codec. FP32 boundary-neighbor tests
include the smallest accepted rounded scale and the largest finite maximum.
This is a numerical certificate under the stated arithmetic assumptions,
not verification of a target hardware divider or compiler settings.

The original range is mandatory for both queries. A different later im2col
window maximum, changed group, clipped scale, stochastic rounding, prequantization
transform or raw BF16 reader is outside this contract. Preserving INT8 gives
an integer fallback only; it cannot implement a later request for original BF16.
Producer admission and all other DAG readers must respect that restriction.

## Actual storage and practical baseline

BF16-representable maxima use two-byte headers; other FP32 maxima use four.
A K256 group with a BF16 maximum occupies 288 packed data bytes plus two
header bytes, versus 512 BF16 bytes. Fine-only INT8 with the same header needs
258 bytes. Thus exact pair preservation is 43.359% smaller than BF16 but
12.403% larger than that fine-only source.

The producer still computes two quantizers after range readiness. Fixed table
ports, bit packing, buffers, header reads, forwarding and decode width all
require implementation. A link's source-throughput lower bound depends on
these stored bytes, not just the width of the decoded coarse integers.

The [native-row study](../reports/statistics/2026-12-04-linear-pair-storage)
therefore compares exact pair preservation with cheaper fine-only requantizers.
For INT8→INT4 on that corpus, their extra source squared error is about 0.5%,
so code identity alone gives weak evidence for spending the additional bit.
The study records stronger differences at other widths and all limitations.
No complete-model quality or physical energy advantage is established.

Appended rounding metadata, nested integer representations and extra residual
bits are established precedents. Relevant primary comparisons include
[RN arithmetic](https://doi.org/10.1109/TC.2010.134),
[DQT](https://arxiv.org/html/2508.09176v1),
[Double Rounding](https://arxiv.org/html/2502.01199v1) and
[NestQuant](https://arxiv.org/html/2506.17870v1). Their training, scale and
activation/weight contracts differ; this reference makes no broad novelty claim.
