"""Independent complete byte-interval counts and conditional service controls.

A 512-bin histogram exhausts every useful 256-code interval in unsigned9.
This is an OFFLINE oracle, not proposed lightweight hardware. Fixed middle
and zero-point-derived windows are separate cheap candidate controls.
"""

import numpy as np


def histogram(codes):
    if (
        codes.dtype != np.int32
        or codes.ndim != 2
        or not len(codes)
        or not 1 <= codes.shape[1] <= 256
        or np.any(codes < 0)
        or np.any(codes > 511)
    ):
        raise ValueError("nonempty unsigned9 M/K<=256 codes required")
    m, k = codes.shape
    offsets = np.arange(m)[:, None] * 512
    counts = np.bincount((codes + offsets).ravel(), minlength=m * 512).reshape(m, 512)
    prefix = np.pad(counts.cumsum(1), ((0, 0), (1, 0)))
    covered = prefix[:, 256:] - prefix[:, :257]
    optimal = covered.argmax(1)
    return prefix, optimal, k - covered.max(1)


def choose(prefix, zero_point, *, limit, family, floating=False):
    """Conditional count control, with equal-degree zero-center ties explicit.

    All LOW rows stay charged. No actual receiver/packed format is implemented
    here. Center-zero gating is symmetrically allowed for all controls; mean
    modes instead retain an extra unscaled integer restoration plus their
    unchanged floating offset. The oracle's search cost is deliberately absent.
    """
    if family not in ("binary", "middle", "header", "oracle") or limit not in (
        0,
        1,
        2,
        4,
        8,
        16,
        32,
        64,
    ):
        raise ValueError("known window family and declared count limit required")
    m = len(prefix)
    rows = np.arange(m)
    k = prefix[:, -1]
    z = np.asarray(zero_point, dtype=np.int32)
    assert z.shape == (m,) and np.all((z >= 0) & (z <= 511))
    lower_degree = k - prefix[:, 256]
    upper = (lower_degree > limit) & (k - lower_degree <= limit)
    start = np.where(upper, 256, 0)
    degree = np.where(upper, k - lower_degree, lower_degree)
    selected = np.zeros(m, np.uint8)

    def centers(first):
        return first if floating else first + 128 - z

    if family == "oracle":
        cover = prefix[:, 256:] - prefix[:, :257]
        start = cover.argmax(1)
        degree = k - cover.max(1)
        selected[:] = 1
    else:
        candidates = []
        if family in ("middle", "header"):
            candidates.append(np.full(m, 128, np.int32))
        if family == "header":
            candidates.append(np.clip(z, 128, 384) - 128)
        for candidate in candidates:
            d = k - (prefix[rows, candidate + 256] - prefix[rows, candidate])
            better = (d <= limit) & (
                (degree > limit)
                | (d < degree)
                | ((d == degree) & (centers(candidate) == 0) & (centers(start) != 0))
            )
            start = np.where(better, candidate, start)
            degree = np.where(better, d, degree)
            selected[better] = 1
    sparse = (degree > 0) & (degree <= limit)
    dense = degree > limit
    negative = prefix[rows, start]
    entries = int(degree[sparse].sum())
    signed_entries = int(degree[sparse & (selected != 0)].sum())
    result = dict(
        low_vectors=m,
        high_vectors=int(dense.sum()),
        sparse_weight_rows=entries,
        sparse_vector_adds=int(np.maximum(degree[sparse] - 1, 0).sum()),
        negative_sparse_weight_rows=int(negative[sparse].sum()),
        nonzero_integer_center_vectors=int(np.count_nonzero(centers(start))),
        floating_offset_vectors=m if floating else 0,
        source_center_updates=int(np.count_nonzero(start)),
        additional_source_selector_bits=(
            dict(binary=0, middle=1, header=2, oracle=9)[family]
        )
        * m,
        signed_index_bits=8 * entries + signed_entries,
        byte_aligned_index_bytes=entries + signed_entries,
        additional_source_counter_bits=(
            dict(binary=0, middle=1, header=2, oracle=0)[family]
        )
        * (limit + 1).bit_length()
        * m,
        selected_alternative_rows=int(selected.sum()),
    )
    return result
