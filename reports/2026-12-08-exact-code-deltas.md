# Exact integer-code deltas: locality and a stronger reuse baseline

True neighboring direct-convolution windows admit useful narrow code differences
in this local sample. Beyond ordinary same/opposite-code reuse, the projected
operand storage falls by 214,392 bytes, or 8.92%. No extra matrix calls are
removed relative to that stronger reuse control, and hardware energy is unmeasured.

## Preserve the encoded operator before changing its representation

For current integer code row `q_r`, let `d_r = q_r - q_(r-1)` and keep an
unscaled previous integer product `z_(r-1) = q_(r-1)*W`. Then the current raw
product is `z_r = z_(r-1) + d_r*W`. Apply the **current** row scale afterward.
Scales may differ between rows; reusing an already scaled preceding output
would generally be wrong.

The proposed runtime uses one ordinary product for a RAW anchor or a range-safe
narrow delta. It requires no additional decision GEMM. Exact-code repetition can
reuse the previous raw product without a delta product. Zero current rows are
already free in the zero-aware baseline. Differential computation itself is
established hardware prior, including Diffy and DSTAR; no new identity or
novelty is claimed here.

For bounded K256/A8/W8 integer products, exact raw-prefix arithmetic is possible
within the stated FP32 integer range. Sixty synthetic checks include changing
current scales, repeated rows and zeros. These are offline arithmetic checks,
not a native receiver or full-network numerical proof. Analog exactness is not
assumed.

## An ordered sample is not a neighboring stream

The existing F4 capture stores evenly spaced tile indices. Treating its sixteen
saved regions as an episode is valid for that serialized sample, but does not
establish adjacent-tile behavior. The first three-operator packed-coordinate
screen finds no beneficial delta4/6 rows. Extending to all twelve geometries,
all real/complex coordinates and K groups gives 18,912 physical source rows,
including 7,728 already-zero rows. Just 65 rows narrow profitably: 3,968 body
bytes before mode overhead and 1,604 bytes after it. Adding an exact zero-delta
mode finds no additional nonzero repeats there.

That weak result must not reject spatial differential methods generally.
Instead, use four existing 6×6 patches per geometry. Each supplies sixteen
**adjacent** 3×3 windows in a local 4×4 raster. No new activation capture is
needed. Direct im2col operands are tap-major, split into K256 groups and
quantized on their own current-row grids. An independent Torch unfold agrees
with the indexing in all twelve geometries.

This is a different direct encoded operator, not a numerically matched F4
replacement. The local raster covers forty-eight patches, not a long video,
whole image, changed inference trajectory or independent media population.

## Strong baseline before assigning credit

The initial direct screen appears to save much more, largely because it counts
same-code repetition as a delta benefit. The numerical control supports
ZERO, RAW4/6/8 and exact positive/negative preceding-code reuse. However, RAW4/6
are unused under this current-amax direct quantizer. Price the stronger
specialized baseline with four modes and two bits; adding DELTA4/6 needs three
bits. The evidence reprices that smaller baseline while preserving the original
generic three-bit control unchanged. Select a delta only when its
32-byte-aligned body is smaller than the strongest RAW/reuse representation.

| Final local statistic | Count |
|---|---:|
| Source rows / K-group episodes | 14,400 / 900 |
| Already-zero rows | 557 |
| Same-code repeats credited to baseline | 4,324 |
| Additional DELTA4 rows | 184 |
| Additional DELTA6 rows | 3,062 |
| Strong baseline body + mode bytes | 2,403,600 |
| Delta candidate body + mode bytes | 2,189,208 |

Both would request 9,519 source-row products per output-panel consumer before
prepared zero-weight filtering. These are source-derived counts, not executed
physical dispatches.
Delta rows still perform a product; their narrower payload is the increment.
No two-product throughput, extra zero skipping or unchanged-width energy saving
is inferred from that payload.

## Hardware costs and next gate

The repeat baseline already needs previous-code and unscaled-result state.
Delta support additionally needs code differences/range reduction and a raw
vector addition on each delta return. A proposed active-context result prefix
occupies 512 bytes at the fixed 128-output interface; retaining many contexts,
RAW/zero resets, return ordering, FIFO readiness and read/write ports require a
finite schedule. Prefix storage cannot simply be declared free, even when its
capacity is shared with the repeat baseline.

Encoded operand capacity differs from unique source-pixel storage and from
actual 256-byte transfers. Packing/coalescing, metadata delivery, bitwidth support
and prefix service must be paid. Full im2col, producer-folded and Winograd paths
remain necessary comparators at matched numerical conditions; this local direct
point is not a whole-model winner.

The useful next question is whether the incremental narrow-delta opportunity
survives on existing contiguous transformer operands and after those hardware
costs. No new model download is needed for that gate. Actual decoder integration
should follow only if the comparison remains promising.

[Complete statistics and verification](statistics/2026-12-08-exact-code-deltas/README.md)
preserve all five screens, initial weak controls, sample indices, per-row modes,
range histograms and exact source/resource records. Every final row mode is
independently repriced. Peak campaign memory stays below 357 MB with zero
soft/hard/OOM events; no weights or model output arrays are archived.
