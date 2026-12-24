# Which stored activations affect capacity?

The [panel schedule](../2026-12-24-panel-release/README.md) begins after a
global statistic. Include the input that survives through expansion and the
partial sums opened by contraction. The first consumed panel has disappeared
by the second cut. The last produced panel was absent at the first one.
Only the other records occupy both. Can their representation remove a
memory conflict without a further change in numerical values?

## Prediction fixed before replay

Use three 128-channel panels and 3136 rows. Keep 192 bytes each for an
input and a pinned residual, 384 for a partial sum and 130 for an ordinary
record including its two-byte header. All capacities are payload. With
41 units of 65536 bytes, the space left after charging all three row
reservations across the two cuts is 278528 bytes. Produce and consume in
order 1, 2, 3. Use a single weight slot with 128 empty vector frames
between expansion and contraction. Keep the final 128 records of panel 2
in ordinary form and move them into the freed input store in these frames.
There are 3008 records in the remaining prefix. For this placement the
number of additional 2048-byte sectors needed from the input store is

    ceil(max(0, prefix_bytes - 278528) / 2048).

The dense prefix costs 391040 bytes and needs 55 sectors. Packing panels
1 and 3 alone cannot remove any of that deficit in this order. A prefix
at most 278528 bytes needs no changes. The schedule allows sequential
streams, two-byte alignment, tight striping and instantaneous reuse, with
no independent copy route. It needs one packet produced or decoded per
ordinary issue. A claim about silicon throughput would require that service
including alignment, control, buffering and vector arithmetic.

## Replay

The three native stage-0 calls on **one image** come from the
[existing capture](../2026-12-04-spatial-grn-transport/README.md).
[Prepared W8](../2026-12-04-grn-gain-placement/README.md) supplies the
projection weights. No new checkpoint or model run is involved. Both
manifests and every input archive are hash checked. Convert each source to
BF16. Per 128 channels choose the smallest power of two covering the
maximum magnitude with signed codes in [−127,127], unit step if all zero.
Round ties to even. This defines the common numerical contract.

Encode the signed exponent and a mode in two bytes. Map q to 2q if
nonnegative, otherwise to −2q−1. For b from 0 to 7, keep b low bits per
symbol, a 128-bit mask and 8−b high bits only where nonzero. Round the
body to 16 bits. Use the shortest packet or 128 literal bytes in mode 8
on a tie or expansion. Decode from the stream alone. A scalar reader
checks the vector encoder. All 28224 packets across the three panels in
each of three calls round trip, including scales. The independent panel
streams supply controls for other orders. The proposed placement only
packs the middle prefix. Its remainder has the same decoded values.

Recompute channel L2 norms, the mean denominator with epsilon 1e-6,
GRN gains and offsets, then project using reconstructed W8 and three
successive FP32 panel accumulations. Exclude the common final bias and
residual. Dense and recovered operands and outputs match byte for byte.
The final column below compares dense quantization with supplying BF16
to this same receiver, by relative Frobenius norm. Neither its reference
nor the receiver participates in encoding.

| Stage-0 block | Panel 2 packed, all rows | Prefix bytes | Extra sectors | Panel 3 prefix instead | Relative change |
|---|---:|---:|---:|---:|---:|
| 0 | 292258 | 280208 | 1 | 272984 | 3.77% |
| 1 | 311090 | 298374 | 10 | 301170 | 3.14% |
| 2 | 317818 | 304732 | 13 | 277778 | 3.01% |

The proposed prefix misses the fixed limit in **all three** calls.
Even an ideal mover spending 183 frames at 130 bytes per frame misses
by at least 8772 and 15500 bytes in the last two if panel 2 spans
both cuts and this packet language is fixed. The first is inconclusive
under that relaxation. One more fixed 64 KiB unit suffices in all three
observations with the codec. The same extra unit is insufficient for
the ordinary dense prefix.

A distinct, retrospective **single** expansion order 1, 3, 2 keeps
contraction in order 1, 2, 3 and makes panel 3 the common panel. The
sector charges would be 0, 12, 0. This needs the same per-channel
accumulation order and final statistic reduction by logical channel.
No decision is based on knowing the future packet lengths in advance.
This alternative was identified after replay and has no independent
validation. Per-image or per-call minima would be optimistic.

## Limits and reproduction

These are observations of capacity and exact reconstruction at a fixed
precision. One capture cannot certify the next input. The encoder has
a raw escape, so a safe deployment still needs worst-case capacity, a
fallback or a separately established input constraint. Compression
has no measured cycle or energy result here. Earlier
[selective packing](../2026-12-21-grn-selective-packing/README.md)
was a different receiver and service comparison.

Use [the CPU job](../../../.github/workflows/grn-overlap-packets.yml)
at [93eeb7ed](https://github.com/Vokerlee/tensor-inference-experiments/commit/93eeb7ed821351b621ecf409aea106aeae695f24)
with pinned NumPy and one BLAS thread. The recorded
[run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51484784155)
includes signed extremes, tie handling and sector boundaries.

    python -m unittest discover -s tests -p test_grn_overlap_packets.py
    python scripts/grn_overlap_packets.py --output /tmp/checked

[Observed data](result.json) include mode counts, stream hashes,
receiver hashes, optimistic byte deficits and whole-panel controls.
The field minimum_bytes_at_55_extra is a lower bound. Receiver hashes
can depend on the BLAS implementation. Compare both paths in one run.
