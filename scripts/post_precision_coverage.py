"""Source-only digit/position diagnostics for established post-F2 quantizers."""

import numpy as np

from one_sided_post_precision import encode_limit, split256
from winograd_precision_control import encode


FORMATS = (
    ("a8", 8, 256),
    ("a9", 9, 256),
    ("a10", 10, 256),
    ("a14", 8191, 256),
    ("a32639", 32639, 256),
    ("a8-nibble", 8, 16),
)
THRESHOLDS = (1, 2, 4, 8)


def encoded(values, precision):
    return (
        encode(values, precision)
        if precision in (8, 9, 10)
        else encode_limit(values, precision)
    )


def split(codes, radix):
    if codes.dtype != np.int32 or codes.ndim != 3 or not 1 <= codes.shape[-1] <= 256:
        raise ValueError("plane/row/K INT32 codes required")
    if radix == 256:
        return split256(codes)
    if radix != 16 or np.any(np.abs(codes) > 127):
        raise ValueError("nibble diagnostic requires symmetric I8 codes")
    high = (codes + 8) // 16
    low = codes - 16 * high
    assert np.all((low >= -8) & (low <= 7)) and np.abs(high).max(initial=0) <= 8
    # HIGH is I8, not another signed nibble: +8 is a valid correction value.
    return low.astype(np.int8), high.astype(np.int8)


def packets(high):
    """Retain small-degree positions/values; full degrees include weak cases."""
    if high.dtype != np.int8 or high.ndim != 3 or not 1 <= high.shape[-1] <= 256:
        raise ValueError("INT8 high parts in one K256 group required")
    flat = high.reshape(-1, high.shape[-1])
    degrees = np.count_nonzero(flat, axis=-1)
    rows = np.flatnonzero((degrees > 0) & (degrees <= 8)).astype(np.uint32)
    offsets = np.zeros(len(rows) + 1, np.uint32)
    offsets[1:] = np.cumsum(degrees[rows], dtype=np.uint32)
    indices = (
        np.concatenate([np.flatnonzero(flat[r]).astype(np.uint8) for r in rows])
        if len(rows)
        else np.empty(0, np.uint8)
    )
    coefficients = (
        np.concatenate(
            [flat[r, indices[offsets[i] : offsets[i + 1]]] for i, r in enumerate(rows)]
        )
        if len(rows)
        else np.empty(0, np.int8)
    )
    return dict(
        high_degree=degrees.reshape(high.shape[:-1]).astype(np.uint16),
        high_maximum=np.max(np.abs(high.astype(np.int32)), axis=-1).astype(np.uint8),
        sparse_rows=rows,
        sparse_offsets=offsets,
        sparse_indices=indices,
        sparse_values=coefficients,
    )


def route_statistics(low, high, *, panels):
    data = packets(high)
    counts = data["high_degree"]
    presence = np.any(low != 0, axis=-1)
    total = int((presence.astype(np.int32) + (counts > 0)).sum()) * panels
    result = []
    for threshold in THRESHOLDS:
        selected = (counts > 0) & (counts <= threshold)
        removed = int(selected.sum()) * panels
        steps = int(counts[selected].sum()) * panels
        physical = {str(b): 0 for b in (64, 128, 256)}
        index_hist = np.zeros(256, np.int64)
        first_hist = np.zeros(256, np.int64)
        flat = high.reshape(-1, high.shape[-1])
        for row in np.flatnonzero(selected.ravel()):
            positions = np.flatnonzero(flat[row])
            index_hist[positions] += panels
            first_hist[positions[0]] += panels
            for burst in (64, 128, 256):
                # Conditional padded K-major/N128 W8 layout, not actual banking.
                addresses = np.concatenate(
                    [
                        np.arange(128 * k, 128 * (k + 1), 64, dtype=np.int64)
                        for k in positions
                    ]
                )
                physical[str(burst)] += (
                    len(np.unique(addresses // burst)) * burst * panels
                )
        result.append(
            dict(
                threshold=threshold,
                eligible_high_vectors=removed,
                dense_part_vectors=total,
                remaining_part_vectors=total - removed,
                padded_vector_steps=steps,
                rhs_row_read_bytes=128 * steps,
                conditional_aligned_burst_read_bytes=physical,
                maximum_high_coefficient=int(
                    data["high_maximum"][selected].max(initial=0)
                ),
                high_index_histogram=index_hist.tolist(),
                first_high_index_histogram=first_hist.tolist(),
            )
        )
    return data, dict(
        low_vectors=int(presence.sum()) * panels,
        high_vectors=int((counts > 0).sum()) * panels,
        dense_part_vectors=total,
        high_degree_histogram=(
            np.bincount(counts.ravel(), minlength=257) * panels
        ).tolist(),
        routes=result,
    )
