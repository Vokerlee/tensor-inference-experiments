# Packed payloads and fixed transfers

`packed_transfer_ledger.py` separates code payload, scale/header metadata and
padding to a declared transaction width. It does not infer chip energy or
actual SRAM transactions from Torch allocations.

Two explicit policies are compared:

- `group-aligned`: every encoded group starts a separate transaction sequence;
- `stream`: groups are concatenated across transaction boundaries, assuming
  enough staging and a legal interface to reconstruct their boundaries.

For128 groups of256 values on a256-byte interface, BF16 payloads occupy256
transactions. INT8 groups with two exponent bytes also occupy256 transactions
if aligned individually: each258-byte packet crosses a boundary. Concatenating
the same encoded groups requires129 transactions. Metadata therefore matters,
and stream packing is a hardware requirement rather than a free property of
the INT8 type. A separate metadata channel would be a different declared model.

Similarly, a single256-value INT4 group halves the transaction count relative
to BF16 under these assumptions, despite using one-quarter of its code payload.
Packing many groups approaches a different ratio. Header bytes default to zero
for a known format; an AUTO stream may need explicit format tags.

The spatial-input encoding edge counts one packet per complete spatial tile
and source-channel group. It includes overlapping windows. It does not assert
that source pixels were encoded only once or stored before the banked gather.
The operand edge uses one scale per final physical K group, including channel
padding. These are alternative hypothetical materialization boundaries; adding
all their transfers is not a valid fused-pipeline schedule by itself.

The retention helper includes encoded activation planes, their scales and
resident double-buffered INT8 weight planes in the shared2MiB argument budget.
It does not silently allocate separate2MiB memories to the two operands.
FP32 result-plane capacity is reported separately. Smaller plane batches or
streamed rows may be necessary even if full transformed weights fit elsewhere.
