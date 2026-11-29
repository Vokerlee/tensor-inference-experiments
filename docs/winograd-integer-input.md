# Integer spatial input transforms

`winograd_input_encoding.py` quantizes actual spatial input tiles before the
Winograd input transform. It is a separate numerical baseline from the older
FP32-transform-then-quantize path in `integer_winograd.py`.

By default one power-of-two scale is shared across all spatial positions and
one K-channel group of a tile. This permits exact integer additions without
per-pixel scale alignment. An optional `source_group` divides K into smaller
groups. Their widened transformed coefficients are aligned by integer shifts
to a single final exponent per physical K group before the matrix product.
This does not assume multiple free scales within one K256 product. Smaller
source groups increase source statistics, metadata and alignment work.

The F(2,3) and F(4,3) transforms use explicit INT32 additions, subtractions and
fixed shifts, independently checked against INT64 matrix multiplication.
Transformed values are requantized to signed symmetric INT4 or INT8. Right
shifts use signed ties-to-even rounding; negative shifts preserve values with
exact left shifts. The returned codes and exponents are authoritative and feed
the integer product oracle without a second range observation or encoding.

The product oracle reconstructs INT8 codes as exactly representable BF16
operands and accumulates each K<=256 product in FP32. Its integer partial sums
are exact under the stated symmetric code bound. Output scaling and the inverse
transform remain FP32; this is not a fully integer output pipeline. CUDA
execution time is not an accelerator timing or energy estimate.

## Costs that remain explicit

- Finding the current tile/group maximum requires retaining its values or
  re-reading them. There is no assumed free streaming scale decision.
- Overlapping windows are encoded independently. There is no implemented
  quantized line buffer or claim of encoding each unique pixel only once.
- Reported tile-source bytes include repeated windows and K padding. They are
  hypothetical packed payloads, not measured source SRAM transfers.
- Scales are counted as INT16 metadata. The experiment stores codes as INT8
  tensors even for INT4; bit packing and transaction alignment are not implemented.
- Per-plane diagnostics and validation reductions are software instrumentation,
  not a proposed zero-cost hardware observer.
- The shared spatial scale can reduce accuracy compared with separate plane
  scales. Both source quantization and post-transform requantization change
  the actual operands consumed by downstream network layers.
- No extra INT4 array throughput, integer ADC contract or photonic precision
  is inferred from the chosen code width.

The established algorithmic baselines include fully quantized group-wise
Winograd in [Pan et al., CVPR 2025](https://arxiv.org/html/2412.19867v2), and
integer shift/add transform engines in
[Andri et al., MICRO 2022](https://arxiv.org/html/2209.12982v1). This implementation
does not reproduce their learned transforms or establish a new algorithm.

## Complete-decoder comparison

The existing `winograd_decoder_pilot.py` accepts
`int8-k256-f{2,4}-source8-a8`, `int8-k256-f{2,4}-source4-a8`, and
`int8-k256-f{2,4}-source8-a4`. These hold the prepared INT8 weight contract
constant while changing spatial-input and final operand widths. Compare against
`int8-k256-a8` / `int8-k256-a4` and the corresponding F4 post-transform controls.
Use explicit cases rather than treating their default case menu as a protocol.
The runner preserves full outputs, per-layer counts, source identities and
prepared-weight evidence. Inputs must be captured from a real pipeline using
the existing reproduction instructions; arbitrary noise is not a generation
quality evaluation.

The additional `int8-k256-f{2,4}-source8-g32-a8` controls use source groups32
and a final operand scale perK256. A constructed cancellation test shows why
the distinction matters: a large spatially constant channel can set a coarse
source scale yet cancel in some Winograd planes. Small channels lost before
that cancellation cannot be recovered by a later per-plane quantizer. This
example is not evidence of its frequency or end-to-end benefit on real models.
