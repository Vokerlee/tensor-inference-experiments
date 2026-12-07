"""Numerical reference for sparse HIGH-activation correction of a W8 dot.

Sparse products accumulate unshifted in FP32, then merge with the LOW dot once.
All HIGH partial sums are exact integers <=2**22. Scaling by 256 is exact;
the final FP32 addition matches casting the exact INT32 group product once.
Arrays and sparse lists are offline reference storage, not a deployed schedule.
"""

import numpy as np

from one_sided_post_precision import full_signed_dot, split256


def multiply(lhs, rhs, *, threshold):
    if (
        type(threshold) is not int
        or threshold not in (0, 1, 2, 4, 8)
        or lhs.dtype != np.int32
        or rhs.dtype != np.int8
        or lhs.ndim != 3
        or rhs.ndim != 3
        or lhs.shape[0] != rhs.shape[0]
        or not 1 <= lhs.shape[2] == rhs.shape[1] <= 256
        or min(*lhs.shape, *rhs.shape) < 1
    ):
        raise ValueError(
            "plane/row/K wide codes, W8 and a declared degree threshold required"
        )
    low, high = split256(lhs)
    output = np.zeros((lhs.shape[0], lhs.shape[1], rhs.shape[2]), np.float32)
    low_vectors = high_vectors = corrections = steps = banks = maximum = 0
    source_sparse_rows = source_sparse_entries = 0
    for plane in range(lhs.shape[0]):
        count = np.count_nonzero(high[plane], axis=-1)
        low_rows = np.flatnonzero(np.any(low[plane] != 0, axis=-1))
        dense_rows = np.flatnonzero(count > threshold)
        sparse_rows = np.flatnonzero((count > 0) & (count <= threshold))
        packets = []
        for row in sparse_rows:
            positions = np.flatnonzero(high[plane, row])
            coefficients = high[plane, row, positions]
            packets.append((row, positions, coefficients))
            maximum = max(maximum, int(np.abs(coefficients.astype(np.int32)).max()))
        source_sparse_rows += len(packets)
        source_sparse_entries += int(count[sparse_rows].sum())
        for start in range(0, rhs.shape[2], 128):
            end = min(start + 128, rhs.shape[2])
            weight = rhs[plane, :, start:end]
            if not np.any(weight):
                continue
            banks += 1
            low_partial = np.zeros((len(lhs[plane]), end - start), np.float32)
            high_partial = np.zeros_like(low_partial)
            if len(low_rows):
                low_partial[low_rows] = full_signed_dot(low[plane, low_rows], weight)
                low_vectors += len(low_rows)
            if len(dense_rows):
                high_partial[dense_rows] = full_signed_dot(
                    high[plane, dense_rows], weight
                )
                high_vectors += len(dense_rows)
            for row, positions, coefficients in packets:
                partial = np.zeros(end - start, np.float32)
                for position, coefficient in zip(positions, coefficients):
                    # Reference multiplication is exact for all INT8 products;
                    # +/-1 and +/-2 also admit sign/shift implementations.
                    partial += weight[position].astype(np.float32) * np.float32(
                        coefficient
                    )
                high_partial[row] = partial
                corrections += 1
                steps += len(positions)
            # Do not add shifted sparse terms to LOW one by one: that can
            # round prematurely. Match the established two-part retirement.
            output[plane, :, start:end] = low_partial + high_partial * np.float32(256)
    return output, dict(
        threshold=threshold,
        matrix_low_vectors=low_vectors,
        matrix_high_vectors=high_vectors,
        issued_vectors=low_vectors + high_vectors,
        sparse_correction_vectors=corrections,
        padded_vector_correction_steps=steps,
        rhs_row_read_bytes=128 * steps,
        maximum_sparse_coefficient=maximum,
        prepared_weight_panels=banks,
        source_high_values_observed=lhs.size,
        source_sparse_rows=source_sparse_rows,
        source_sparse_entries=source_sparse_entries,
        source_sparse_count_and_entry_bytes=2 * source_sparse_rows
        + 2 * source_sparse_entries,
    )
