"""Known exact byte-window recodings of unchanged unsigned affine9 codes.

Lower/upper windows are the existing binary/complement baseline. The middle
window uses signed ternary HIGH. Counts are conditional action/descriptor
models, not a synthesized controller, energy estimate or new quantizer.
"""

from math import ceil, log2

import numpy as np


def validate(codes):
    if (
        codes.dtype != np.int32
        or codes.ndim != 2
        or not 1 <= codes.shape[1] <= 256
        or not len(codes)
        or np.any(codes < 0)
        or np.any(codes > 511)
    ):
        raise ValueError("nonempty M/K<=256 unsigned affine9 INT32 codes required")


def recode(codes, formats):
    """Return signed LOW/HIGH and anchor, with u=LOW+256*HIGH+anchor.

    Formats 0/1/2 use anchors128/384/256. Source zero points and scales remain
    caller-owned. In an ordinary epilogue the center is anchor minus zero point.
    """
    validate(codes)
    if (
        formats.dtype != np.uint8
        or formats.shape != (len(codes),)
        or np.any(formats > 2)
    ):
        raise ValueError("one lower/upper/middle format per row required")
    anchor = np.array([128, 384, 256], np.int16)[formats]
    shifted = codes - anchor[:, None]
    high = ((shifted + 128) // 256).astype(np.int8)
    low = (shifted - 256 * high.astype(np.int32)).astype(np.int8)
    assert np.abs(high.astype(np.int16)).max() <= 1
    assert np.array_equal(
        low.astype(np.int32) + 256 * high.astype(np.int32) + anchor[:, None], codes
    )
    return low, high, anchor


def select(codes, *, limit, panels=1):
    """Fixed zero/sparse/dense rule; minimize gathers on an array-count tie.

    The middle candidate is accepted only at degree<=limit and strictly lower
    degree than the baseline, or when it removes a dense HIGH vector. No array
    product chooses the route. Signed index/selector costs remain explicit.
    """
    validate(codes)
    if limit not in (0, 1, 2, 4) or type(panels) is not int or panels < 1:
        raise ValueError("limit0/1/2/4 and positive output-panel count required")
    m, k = codes.shape
    high_degree = np.count_nonzero(codes >= 256, axis=1)
    upper = (high_degree > limit) & (k - high_degree <= limit)
    original = np.where(upper, k - high_degree, high_degree)
    middle_negative = np.count_nonzero(codes < 128, axis=1)
    middle_positive = np.count_nonzero(codes >= 384, axis=1)
    middle = middle_negative + middle_positive
    chosen = (middle <= limit) & ((original > limit) | (middle < original))
    formats = np.where(chosen, 2, upper.astype(np.uint8)).astype(np.uint8)
    degree = np.where(chosen, middle, original)
    original_sparse = (original > 0) & (original <= limit)
    selected_sparse = (degree > 0) & (degree <= limit)
    old_entries = int(original[original_sparse].sum())
    entries = int(degree[selected_sparse].sum())
    signed_entries = int(middle[chosen].sum())
    count_bits = ceil(log2(limit + 1))
    baseline = dict(
        low_array_vectors=m * panels,
        high_array_vectors=int(np.count_nonzero(original > limit)) * panels,
        sparse_weight_row_reads=old_entries * panels,
        sparse_accumulation_vector_adds=int(
            np.maximum(original[original_sparse] - 1, 0).sum()
        )
        * panels,
        negative_sparse_weight_rows=int(original[upper].sum()) * panels,
        center_scalar_updates=int(upper.sum()),
        route_header_bits=3 * m,
        sparse_index_bits=8 * old_entries,
        sparse_count_bits=count_bits * int(original_sparse.sum()),
    )
    candidate = dict(
        low_array_vectors=m * panels,
        high_array_vectors=int(np.count_nonzero(degree > limit)) * panels,
        sparse_weight_row_reads=entries * panels,
        sparse_accumulation_vector_adds=int(
            np.maximum(degree[selected_sparse] - 1, 0).sum()
        )
        * panels,
        negative_sparse_weight_rows=int(
            original[upper & ~chosen].sum() + middle_negative[chosen].sum()
        )
        * panels,
        center_scalar_updates=int(np.count_nonzero(formats)),
        route_header_bits=3 * m,
        # Conservative extra bitmap even if a future route encoding could
        # assign an unused code. Source descriptors are not repeated over N.
        additional_middle_selector_bits=m,
        sparse_index_bits=8 * entries + signed_entries,
        sparse_count_bits=count_bits * int(selected_sparse.sum()),
        packed_sparse_index_bytes=(8 * entries + signed_entries + 7) // 8,
        byte_aligned_sparse_index_bytes=entries + signed_entries,
        additional_high_degree_counter_bits=3 * m,
        source_top_two_bit_tests=m * k,
        source_low_sign_bit_toggles=int(chosen.sum()) * k,
        middle_rows=int(chosen.sum()),
        newly_elided_high_rows=int(np.count_nonzero(chosen & (original > limit))),
    )
    return dict(
        limit=limit,
        formats=formats.tolist(),
        original_degree=original.tolist(),
        selected_degree=degree.tolist(),
        baseline=baseline,
        candidate=candidate,
    )
