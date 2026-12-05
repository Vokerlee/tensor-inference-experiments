"""Independent wide-source quantization, spatial oracle and presence replay.

No new producer encoder, evaluator, transform, retirement or statistics helper
is imported. The separately tested symbolic range-bound module is shared.
"""

import numpy as np

from array_evidence_audit import array_identity, audit_fields
from winograd_integer_bounds import stage_bounds


def encode_rows(values, bits):
    flat = values.reshape(len(values), -1)
    maximum = np.max(np.abs(flat), axis=1)
    limit = 2 ** (bits - 1) - 1
    with np.errstate(under="ignore"):
        divided = np.divide(maximum, np.float32(limit))
        floor = np.nextafter(np.float32(0), np.float32(1))
        steps = np.where(maximum == 0, np.float32(1), np.maximum(divided, floor))
        normalized = np.divide(flat, steps[:, None])
    codes = np.rint(normalized).astype(np.int32).reshape(values.shape)
    assert np.abs(codes).max(initial=0) <= limit
    return codes, steps, int(((maximum > 0) & (divided == 0)).sum())


def direct_regions(codes, kernel):
    """All 16 outputs per6x6 region, unlike the producer's four2x2 calls."""
    regions, channels = codes.shape[:2]
    window = np.lib.stride_tricks.sliding_window_view(codes, (3, 3), axis=(-2, -1))
    operand = window.transpose(0, 2, 3, 1, 4, 5).reshape(-1, 9 * channels)
    # Exact integer binary64 products/sums; no approximate low-precision backend.
    wide = (
        operand.astype(np.float64)
        @ kernel.reshape(len(kernel), -1).astype(np.float64).T
    )
    assert (
        np.equal(wide, np.rint(wide)).all()
        and np.abs(wide).max(initial=0) <= 9 * channels * 1023 * 127
    )
    return (
        wide.astype(np.int32).reshape(regions, 4, 4, len(kernel)).transpose(0, 3, 1, 2)
    )


def subtile_order(values):
    r, n = values.shape[:2]
    return (
        values.reshape(r, n, 2, 2, 2, 2)
        .transpose(0, 2, 4, 1, 3, 5)
        .reshape(4 * r, n, 2, 2)
    )


def transform_source(codes):
    tiles = np.concatenate(
        [
            codes[:, None, :, y : y + 4, x : x + 4]
            for y, x in ((0, 0), (0, 2), (2, 0), (2, 2))
        ],
        axis=1,
    ).reshape(-1, codes.shape[1], 4, 4)

    def line(v):
        return np.stack(
            (
                v[..., 0] - v[..., 2],
                v[..., 1] + v[..., 2],
                v[..., 2] - v[..., 1],
                v[..., 1] - v[..., 3],
            ),
            axis=-1,
        )

    result = line(line(tiles).swapaxes(-2, -1)).swapaxes(-2, -1)
    return result.transpose(2, 3, 0, 1).reshape(16, len(tiles), codes.shape[1])


def transform_weight(kernel):
    def line(v):
        return np.stack(
            (
                v[..., 0],
                v[..., 0] + v[..., 1] + v[..., 2],
                v[..., 0] - v[..., 1] + v[..., 2],
                v[..., 2],
            ),
            axis=-1,
        )

    result = line(line(kernel.astype(np.int32)).swapaxes(-2, -1)).swapaxes(-2, -1)
    return result.transpose(2, 3, 1, 0).reshape(16, kernel.shape[1], len(kernel))


def statistics(codes, kernel, bits):
    source, weight = transform_source(codes), transform_weight(kernel)
    parts = []
    for array in (source, weight):
        high = np.where(np.abs(array) > 127, (array + 64) // 128, 0)
        parts.append((array - 128 * high, high))
    lhs, rhs = parts
    rows = np.stack(
        [np.count_nonzero(np.any(part != 0, axis=-1), axis=-1) for part in lhs]
    )
    pairs = np.zeros((2, 2), np.int64)
    for plane in range(16):
        for start in range(0, len(kernel), 128):
            presence = np.array(
                [np.any(part[plane, :, start : start + 128]) for part in rhs], np.int64
            )
            pairs += np.outer(rows[:, plane], presence)
    return dict(
        source_transform_identity=array_identity(source),
        values=source.size,
        high_nonzero_values=int(np.count_nonzero(lhs[1])),
        low_nonzero_vectors=int(rows[0].sum()),
        high_nonzero_vectors=int(rows[1].sum()),
        plane_low_nonzero_vectors=rows[0].tolist(),
        plane_high_nonzero_vectors=rows[1].tolist(),
        stage_bounds=stage_bounds(2 ** (bits - 1) - 1, 127, codes.shape[1]),
        forced_f2_presence_digit_pair_vectors=pairs.tolist(),
    )


def check_case(patches, weights, bias, reference, case, saved, parent=None):
    bits = case["activation_bits"]
    assert bits in (8, 9, 10, 11) and case["weight_bits"] == 8
    output = np.zeros((len(patches), len(weights), 4, 4), np.float32)
    integer_values = 0
    assert len(case["groups"]) == (weights.shape[1] + 255) // 256
    for group, start in enumerate(range(0, weights.shape[1], 256)):
        codes, step, clamps = encode_rows(patches[:, start : start + 256], bits)
        kernel, weight_step, _ = encode_rows(weights[:, start : start + 256], 8)
        integer = direct_regions(codes, kernel)
        tiled = subtile_order(integer)
        actual = dict(
            group=group,
            source_code_identity=array_identity(codes),
            source_step_identity=array_identity(step),
            weight_code_identity=array_identity(kernel.astype(np.int8)),
            weight_step_identity=array_identity(weight_step),
            integer_output_identity=array_identity(tiled),
            source_minimum_step_clamped_groups=clamps,
            **statistics(codes, kernel, bits),
        )
        assert actual == case["groups"][group]
        integer_values += integer.size
        if parent is not None:
            np.testing.assert_array_equal(tiled, parent["integer_group_outputs"][group])
            np.testing.assert_array_equal(step, parent["source_steps"][group])
            np.testing.assert_array_equal(weight_step, parent["weight_steps"][group])
        scaled = integer.astype(np.float32) * step[:, None, None, None]
        output += scaled * weight_step[None, :, None, None]
    if bias is not None:
        output += bias[None, :, None, None]
    assert array_identity(output) == case["output_identity"]
    assert case["parent_eight_bit_integer_and_retirement_identical"] is (bits == 8)
    if parent is not None:
        np.testing.assert_array_equal(output, parent["group_retired_fp32"])
    error = output.astype(np.float64) - reference
    per_region = np.square(error).sum((1, 2, 3))
    energy = float(np.square(reference).sum((1, 2, 3)).sum())
    sse = float(per_region.sum())
    metrics = dict(
        sum_squared_error=sse,
        reference_squared_energy=energy,
        relative_l2=float(np.sqrt(sse / energy)) if energy else None,
        rmse=float(np.sqrt(sse / output.size)),
        maximum_absolute_error=float(np.abs(error).max(initial=0)),
        output_values=output.size,
    )
    audit_fields(metrics, case["metrics"])
    np.testing.assert_array_equal(saved[f"a{bits}-region-error-squared"], per_region)
    return integer_values, output.size
