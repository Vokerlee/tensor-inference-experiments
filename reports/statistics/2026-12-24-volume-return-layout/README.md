# A bounded return path for exact three-axis filtering

The [geometry screen](../2026-12-24-narrow-filtering/README.md) left
11 of 90 calls below the direct estimate with wide weights. Can that
work be scheduled, and can the ordinary inverse keep up? The two
checks below separate a property of the inverse from the price of
a particular device. Their common arithmetic is a fixed symmetric
INT8 input and filter tensor, with one shared activation step and
per-output weight steps applied only after complete integer sums.

## Change of coordinates

A completed three-axis transform product can update eight spatial
outputs. Store eight other integer combinations instead. The
[generator](../../../scripts/inverse_fanout.py) constructs basis rows
as tensor products from (1,0), (0,1), (1,1) and (1,−1). Each row
touches 27 of 64 products. A row is encoded by three symbols.
To keep each product at four or fewer updates, each symbol appears
twice per axis, no two words agree in two axes and the graph joining
equal symbols has no triangle. The
[enumerator](../../../scripts/check_inverse_fanout.py) generates
triples of perfect matchings with these conditions, up to relabeling
vertices and permuting axes. It then tries every permutation of the
four symbols in each axis. A single invertible construction suffices
for the upper bound. The enumeration is not a classification of
unrestricted arithmetic programs.

Four representative graphs gave 55296 presentations, allowing repeats
under symmetries. The chosen integer matrix has absolute determinant
one. Exact elimination verifies the inverse and every signed route.
Peak fan-out drops from eight to four. Eight products touch two
accumulators, 24 touch three and 32 touch four. Both the original
and the new layout perform 216 updates. Each new coefficient is a
signed power of two of magnitude at most eight or zero.
[Basis, inverse and routes](routes.json) ·
[code](https://github.com/Vokerlee/tensor-inference-experiments/commit/e8ffbe1db2839fb3bdf9438be70f6808004b48f3) ·
[CPU run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51491695674).

## Finite service test

Use the complete four-frame prefix of a 5 by 32 by 32 output with 256
input channels and 256 or 1024 output channels. Both implementations
leave the odd frame outside the test. The complete prefix contains
512 tiles. The two shapes are from one existing 256-resolution LTX
manifest. All numbers are conditional service frames. No model was run.

- One backing port transfers 256 bytes per frame. The producer rotates
  three scratch buffers. Per tile it fetches 64 vectors, applies 192
  vector additions and writes 128 digit vectors. Steady state overlaps
  the next 64 reads with the previous 128 writes in distinct slots.
  Total preparation costs 98496 frames. It runs once for all output
  groups. Each scratch buffer has two 64-vector arrays of 256 signed
  16-bit lanes. A transform step has two source reads and one write.
- Per group the 64 weight panels are each 64 KiB. Each is programmed
  in 256 frames, then reused for 1024 consecutive issues, low digit
  then high digit per tile. The matrix takes 256 eight-bit activations
  against 128 outputs with 13-bit signed weights stored in 16 bits.
  It emits exact signed 32-bit dots. A floating-point return is not
  automatically equivalent. Both the result delay and the time before
  overwriting a weight context are set to 384, a design assumption.
- Combine one pair in two frames. Two independent 128-lane shift/add
  updates per frame reach four distinct destinations before the next
  pair. Allow arbitrary bank selection, one read and one write per
  selected bank. Static first writes avoid a clearing pass.
  Eight banks, each storing 512 vectors of 512 bytes, occupy 2 MiB.
- The inverse is computed modulo 2^32. Two pairs of registers permit
  reading eight rows in four frames and decoding in ten while the
  previous tile drains in sixteen. The final signed result, before
  exact division by eight, fits. The arithmetic check deliberately
  reaches a 7134953472 unwrapped intermediate. Saturation is invalid.
- For eight output groups the common memory reservation reaches
  63.5 MiB. This includes the 1.5 MiB source, 16 MiB digit stream,
  32 MiB prepared weights and seven 2 MiB results. The final result
  reuses retired digit storage. Other simultaneously live branches
  and metadata have only 0.5 MiB left at a 64 MiB limit.

| Output groups | One context | Two contexts | Direct, free weights | Direct, serialized weights |
|---|---:|---:|---:|---:|
| 2 | 327908 | 279524 | 212064 | 218976 |
| 8 | 1016144 | 822608 | 848256 | 875904 |

The direct lower bound counts every nonpadding tap once, permits
perfect packing and free preparation, reads and drain. It is a bound
for dense direct arithmetic only. Shape-specific values, shared
arithmetic and other filter algorithms are outside it. One weight
slot loses 24192 frames per group waiting for reuse. Two slots hide
that wait, with no free simultaneous panel load on the source port.

## Ordinary placement and limits

Keep the spatial sums and serve each product with at most two updates
per frame. For every eight-way plane, buffer the accumulated backlog.
Follow it with two planes needing at most two updates per product.
Each light plane gives one free frame per pair to clear old work.
The scheduler reaches the same issue rate with 256 queued vectors
plus the current register. That is 128 KiB of queue payload. If
available, this option avoids the basis decoder. The memory can fit
in the proposed argument capacity if a suitable path and ports are
provided. Additional weight interleaving or finer programming can
also change the queue requirement. The coordinate layout offers a
choice of service placement, not an unconditional speed advantage.

The [finite checker](../../../scripts/check_volume_return.py) verifies
the service events, addresses, explicit decode, modular extrema and
ordinary buffered issue. The arithmetic checks use four synthetic
full-reduction cases. Timing assumes unit vector operations and the
stated ports. It excludes scale collection before the common integer
boundary, conversion to the next operator, task quality, clock rate,
area and energy. These cases are not a silicon latency claim.

[Schedule data](result.json) ·
[code](https://github.com/Vokerlee/tensor-inference-experiments/commit/19768873fc44c9de0ab5c9a116338ca2121bb688) ·
[CPU run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51492392313).
Use the standard library from the experiments root.

    python3 -B scripts/check_inverse_fanout.py --output routes.json
    python3 -B scripts/check_volume_return.py --output result.json
