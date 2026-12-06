"""Conditional I32 partial-forwarding activity, not a physical energy model.

One fixed W8 bank spans K256/N128. Each physical stage handles one or two
adjacent logical K positions. Samples advance without stalls; a stage skew
changes arrival time but not its temporal token order. No output-stationary,
transparent-stage or bit-serial topology is implied by this reference.
"""

import numpy as np


def prefix(codes, weights, *, lanes, placement):
    if (
        codes.dtype != np.int8
        or weights.dtype != np.int8
        or codes.ndim != 2
        or weights.ndim != 2
        or not 1 <= codes.shape[1] == weights.shape[0] <= 256
        or not 1 <= weights.shape[1] <= 128
        or codes.shape[0] < 1
        or lanes not in (1, 2)
        or placement not in ("front", "back")
    ):
        raise ValueError("I8 rows/W8, K<=256, N<=128 and declared topology required")
    offset = 0 if placement == "front" else 256 - codes.shape[1]
    left = np.zeros((codes.shape[0], 256), np.int32)
    right = np.zeros((256, 128), np.int32)
    left[:, offset : offset + codes.shape[1]] = codes
    right[offset : offset + weights.shape[0], : weights.shape[1]] = weights
    products = left[:, :, None] * right[None, :, :]
    live = int(np.count_nonzero(products))
    np.cumsum(products, axis=1, dtype=np.int32, out=products)
    # The last boundary is the output and is excluded from internal-hop counts.
    return products[:, lanes - 1 :: lanes, :], live


def popcount(values):
    return int(np.bitwise_count(values).sum(dtype=np.uint64))


def transitions(values):
    """XOR at the SAME register between successive tokens, not adjacent stages."""
    bits = np.asarray(values).view(np.uint32)
    if not len(bits):
        return dict(adjacent_xor_bits=0, zero_start_xor_bits=0, zero_end_xor_bits=0)
    return dict(
        adjacent_xor_bits=popcount(bits[1:] ^ bits[:-1]),
        zero_start_xor_bits=popcount(bits[0]),
        zero_end_xor_bits=popcount(bits[-1]),
    )


def stream(low, high, low_present, high_present, *, order, schedule):
    if (
        low.dtype != np.int32
        or high.dtype != np.int32
        or low.shape != high.shape
        or low.ndim != 3
        or low.shape[-1] != 128
        or low.shape[1] not in (128, 256)
        or low_present.shape != (len(low),)
        or high_present.shape != (len(low),)
        or sorted(order) != list(range(len(low)))
        or schedule not in ("low-only", "interleaved", "batched")
    ):
        raise ValueError("matched physical prefixes, row masks and order required")
    # A9 contains a nonzero LOW in every row needing HIGH; this simplifies the
    # coalescing storage bound and must not silently transfer to a wider format.
    if np.any(high_present & ~low_present):
        raise ValueError("A9 HIGH-only row lies outside this coalescing contract")
    rows = list(order)
    low_ids = [r for r in rows if low_present[r]]
    high_ids = [r for r in rows if high_present[r]]
    row_id_bytes = max(1, ((len(low) - 1).bit_length() + 7) // 8)
    if schedule == "low-only":
        tokens = [(0, r) for r in low_ids]
    elif schedule == "batched":
        tokens = [(0, r) for r in low_ids] + [(1, r) for r in high_ids]
    else:
        tokens = [
            (kind, r)
            for r in rows
            for kind, present in ((0, low_present), (1, high_present))
            if present[r]
        ]
    values = (
        np.stack([(low if kind == 0 else high)[r] for kind, r in tokens])
        if tokens
        else np.empty((0, low.shape[1], 128), np.int32)
    )
    internal = values[:, :-1]
    counts = dict(
        tokens=len(tokens),
        internal_register_word_slots=internal.size,
        nonzero_internal_word_hops=int(np.count_nonzero(internal)),
        **{"internal_" + k: v for k, v in transitions(internal).items()},
        uncoalesced_output_frames=len(tokens),
        coalesced_output_frames=len(low_ids),
        uncoalesced_output_bytes=512 * len(tokens),
        coalesced_output_bytes=512 * len(low_ids),
        coalescing_partial_state_bytes=(
            0
            if schedule == "low-only"
            else 512 * (len(high_ids) if schedule == "batched" else bool(high_ids))
        ),
        coalescing_scale_adjustments=(
            128 * len(high_ids) if schedule != "low-only" else 0
        ),
        coalescing_scalar_adds=128 * len(high_ids) if schedule != "low-only" else 0,
        coalescing_partial_tag_bytes=(
            row_id_bytes * len(high_ids) if schedule == "batched" else 0
        ),
        coalesced_output_reorder_tag_bytes=(
            row_id_bytes * len(low_ids) if schedule == "batched" else 0
        ),
    )
    fp32 = values[:, -1].astype(np.float32)
    counts.update({"output_fp32_" + k: v for k, v in transitions(fp32).items()})
    # Coarse-only rows retire during the LOW batch; refined rows retire during
    # HIGH. Keeping the original output order instead would require more state.
    final_ids = (
        [r for r in low_ids if not high_present[r]] + high_ids
        if schedule == "batched"
        else low_ids
    )
    merged = low[final_ids, -1].astype(np.int64)
    if schedule != "low-only":
        merged += 256 * high[final_ids, -1].astype(np.int64)
    assert np.abs(merged).max(initial=0) < 2**24
    counts.update(
        {
            "coalesced_output_fp32_" + k: v
            for k, v in transitions(merged.astype(np.float32)).items()
        }
    )
    return counts
