"""Exact spatial residuals around an integer Winograd LOW computation.

Known linear decomposition, not a new convolution identity. Both paths use
one common compatible filter and source scale. Action counts are alternatives,
not target clocks/energy; typed integer reconstruction remains a proposal.
"""

import numpy as np

from compatible_integer_modes import _input_axis, execute
from constrained_winograd_weights import recover_spatial
from exact_dyadic_packing import normalize_integer
from one_sided_post_precision import split256


def split(values, bits):
    if (
        values.dtype != np.int32
        or bits not in (6, 7, 8)
        or np.any(np.abs(values.astype(np.int64)) > 8128)
    ):
        raise ValueError("bounded INT32 source and LOW6/7/8 required")
    base = 1 << bits
    high = (values + base // 2) // base
    return values - base * high, high


def transform(source):
    if (
        source.dtype != np.int32
        or source.ndim != 4
        or source.shape[-2:] != (4, 4)
        or not 1 <= source.shape[1] <= 256
        or np.any(np.abs(source.astype(np.int64)) > 8128)
    ):
        raise ValueError("bounded M/C/4/4 source with C1..256 required")
    return _input_axis(_input_axis(source, 2), 3)


def transformed_work(source, *, limit, normalize):
    if limit not in (0, 1, 2, 4):
        raise ValueError("fixed sparse limit0/1/2/4 required")
    t = (
        transform(source)
        .transpose(2, 3, 0, 1)
        .reshape(16, len(source), source.shape[1])
    )
    t = np.pad(t, ((0, 0), (0, 0), (0, 256 - source.shape[1])))
    shifts = {}
    if normalize:
        t, _, shifts = normalize_integer(t, np.zeros((16, len(source), 1), np.int32))
    low, high = split256(t)
    degrees = np.count_nonzero(high, axis=-1)
    sparse = (degrees > 0) & (degrees <= limit)
    return dict(
        low_array_vectors=int(np.count_nonzero(np.any(low != 0, axis=-1))),
        high_array_vectors=int(np.count_nonzero(degrees > limit)),
        sparse_weight_row_uses=int(degrees[sparse].sum()),
        sparse_nonsign_coefficient_vectors=int(
            np.count_nonzero((np.abs(high.astype(np.int32)) > 1) & sparse[..., None])
        ),
        sparse_accumulation_vector_adds=int(np.maximum(degrees[sparse] - 1, 0).sum()),
        high_merge_vectors=int(np.count_nonzero(degrees)),
        inverse_scalar_additions_per_output_channel=24 * len(source),
        transform_scalar_additions=32 * len(source) * source.shape[1],
        high_degree_histogram=np.bincount(degrees.ravel(), minlength=257).tolist(),
        normalization_reduction_valid_values=16 * len(source) * source.shape[1]
        if normalize
        else 0,
        normalization_shift_metadata_bits=16 * len(source) * 5 if normalize else 0,
        normalization_restored_product_vectors=shifts.get(
            "rows_with_removed_common_bits", 0
        ),
        normalization=shifts or None,
    )


def spatial_work(high):
    if high.dtype != np.int32 or high.ndim != 4 or high.shape[-2:] != (4, 4):
        raise ValueError("M/C/4/4 integer residual required")
    degree = nonunit = active_outputs = 0
    for p in range(2):
        for r in range(2):
            patch = high[:, :, p : p + 3, r : r + 3]
            degree += int(np.count_nonzero(patch))
            nonunit += int(np.count_nonzero(np.abs(patch) > 1))
            active_outputs += int(np.count_nonzero(np.any(patch != 0, axis=(1, 2, 3))))
    return dict(
        sparse_weight_row_uses=degree,
        sparse_coefficient_vector_multiplies=nonunit,
        residual_accumulation_vector_adds=degree,
        residual_shift_and_merge_vectors=active_outputs,
        source_high_values=int(np.count_nonzero(high)),
        source_scalar_split_values=high.size,
        source_high_maximum=int(np.abs(high).max(initial=0)),
        required_residual_output_bytes_per_N128=4 * len(high) * 128 * 8,
        spatial_weight_row_logical_bytes=256,
        scope="Per N128 panel, assuming active I16 spatial weight vectors and INT64 residual accumulation. Logical reads/adds are not physical SRAM operations. A separate residual buffer is charged; fusion needs another proven schedule.",
    )


def action_frontier(source):
    """All fixed choices at one source; no receiving product selects a mode."""
    baseline = []
    hybrid = []
    for normalize in (False, True):
        for limit in (0, 1, 2, 4):
            baseline.append(
                dict(
                    normalize=normalize,
                    limit=limit,
                    work=transformed_work(source, limit=limit, normalize=normalize),
                )
            )
    for bits in (6, 7, 8):
        low, high = split(source, bits)
        sparse = spatial_work(high)
        for normalize in (False, True):
            for limit in (0, 1, 2, 4):
                hybrid.append(
                    dict(
                        bits=bits,
                        normalize=normalize,
                        limit=limit,
                        main=transformed_work(low, limit=limit, normalize=normalize),
                        spatial=sparse,
                    )
                )
    return dict(baseline=baseline, hybrid=hybrid)


def hybrid(source, transformed, *, bits):
    """Execute a full source group: LOW digit GEMMs plus sparse spatial gathers.

    This is an offline CPU functional oracle, with INT64 reconstructed partials.
    No FP32 conversion/scaling occurs until both required terms have been added.
    """
    q = recover_spatial(transformed)
    low, high = split(source, bits)
    main = execute(low, transformed, "winograd").output
    residual = np.zeros_like(main)
    for p in range(2):
        for r in range(2):
            for i in range(3):
                for j in range(3):
                    m, c = np.nonzero(high[:, :, p + i, r + j])
                    for first in range(0, len(m), 256):
                        mm, cc = m[first : first + 256], c[first : first + 256]
                        values = (
                            high[mm, cc, p + i, r + j].astype(np.int64)[:, None]
                            * q[:, cc, i, j].T
                        )
                        np.add.at(residual[:, :, p, r], mm, values)
    return main + (residual << bits)


def paired(source, transformed, *, bits):
    """Independent filter/source pairs: S/4/4, no channel reduction or cross-pairs.

    Scalar integer verification for sampled original channel/filter pairs; this
    does not execute a target K256 receiver or claim a full network output.
    """
    if (
        source.dtype != np.int32
        or source.ndim != 3
        or source.shape[-2:] != (4, 4)
        or transformed.shape != source.shape
    ):
        raise ValueError(
            "matching integer S/4/4 source and compatible filters required"
        )
    q = recover_spatial(transformed)
    low, high = split(source, bits)
    t = _input_axis(_input_axis(low.astype(np.int64), 1), 2)
    products = t * transformed.astype(np.int64)
    a = np.array([[1, 1, 1, 0], [0, 1, -1, -1]], np.int64)
    output = a @ products @ a.T
    residual = np.empty(output.shape, np.int64)
    for p in range(2):
        for r in range(2):
            residual[:, p, r] = np.sum(
                high[:, p : p + 3, r : r + 3].astype(np.int64) * q, axis=(1, 2)
            )
    return output + (residual << bits)
