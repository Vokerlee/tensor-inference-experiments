"""Current-region source precision screen with an offline exact direct oracle.

This does not extend the existing INT8-only Winograd executor. Wider source
codes use a separate INT32 contract. Extra direct products validate quality;
they are never work performed by a deployed precision selector.
"""

import numpy as np

from array_evidence_audit import array_identity
from probe_spatial_affine_winograd import windows
from probe_spatial_digit_quality import scale_steps
from regional_int8_quantization import EncodedRows, encode_rows
from spatial_affine_winograd import B, transform_weights
from spatial_digit_execution import assemble_tiles
from winograd_integer_bounds import stage_bounds


def encode_source(values, bits):
    if type(bits) is not int or bits not in (8, 9, 10, 11):
        raise ValueError("source precision8/9/10/11 required")
    if bits == 8:
        old = encode_rows(values, "linear")
        return EncodedRows(
            old.codes.astype(np.int32), old.steps, None, old.minimum_step_clamped_groups
        )
    values = np.asarray(values)
    if (
        values.dtype != np.float32
        or values.ndim < 2
        or min(values.shape) < 1
        or not np.isfinite(values).all()
    ):
        raise ValueError("finite nonempty FP32 source rows required")
    limit = 2 ** (bits - 1) - 1
    maximum = np.max(np.abs(values), axis=tuple(range(1, values.ndim)))
    with np.errstate(under="ignore"):
        step = maximum / np.float32(limit)
        minimum = np.nextafter(np.float32(0), np.float32(1))
    clamped = (maximum > 0) & (step == 0)
    step = np.where(maximum == 0, np.float32(1), np.maximum(step, minimum))
    with np.errstate(under="ignore"):
        rounded = np.rint(
            values / step.reshape((len(values),) + (1,) * (values.ndim - 1))
        )
    if not np.isfinite(rounded).all() or np.abs(rounded).max() > limit:
        raise ValueError("wide source normalization exceeded its symmetric domain")
    return EncodedRows(rounded.astype(np.int32), step, None, int(clamped.sum()))


def direct_oracle(source, weights, bits):
    """One K<=256, N<=128 group; binary64 products/sums are exact integers."""
    if type(bits) is not int or bits not in (8, 9, 10, 11):
        raise ValueError("supported source precision required")
    limit = 2 ** (bits - 1) - 1
    if (
        source.dtype != np.int32
        or weights.dtype != np.int8
        or source.ndim != 4
        or weights.ndim != 4
        or source.shape[-2:] != (4, 4)
        or weights.shape[-2:] != (3, 3)
        or min(*source.shape, *weights.shape) < 1
        or not 1 <= source.shape[1] == weights.shape[1] <= 256
        or weights.shape[0] > 128
        or np.abs(source.astype(np.int64)).max() > limit
        or np.any(weights == -128)
    ):
        raise ValueError(
            "bounded wide source and symmetric INT8 kernel in one K256/N128 group required"
        )
    bound = 9 * source.shape[1] * limit * 127
    result = np.empty((len(source), len(weights), 2, 2), np.int32)
    kernel = weights.astype(np.float64)
    for y in range(2):
        for x in range(2):
            value = np.einsum(
                "mcij,ncij->mn",
                source[:, :, y : y + 3, x : x + 3].astype(np.float64),
                kernel,
                optimize=True,
            )
            if (
                not np.equal(value, np.rint(value)).all()
                or np.abs(value).max(initial=0) > bound
            ):
                raise ValueError("offline integer oracle contract violated")
            result[:, :, y, x] = value.astype(np.int32)
    return result


def source_digit_statistics(tiles, bits):
    transformed = B @ tiles @ B.T
    wide = transformed.transpose(2, 3, 0, 1).reshape(16, *transformed.shape[:2])
    high = np.where(np.abs(wide) > 127, (wide + 64) // 128, 0)
    low = wide - 128 * high
    assert max(np.abs(low).max(initial=0), np.abs(high).max(initial=0)) <= 127
    return dict(
        source_transform_identity=array_identity(wide),
        values=wide.size,
        high_nonzero_values=int(np.count_nonzero(high)),
        low_nonzero_vectors=int(np.any(low != 0, -1).sum()),
        high_nonzero_vectors=int(np.any(high != 0, -1).sum()),
        plane_low_nonzero_vectors=np.any(low != 0, -1).sum(-1).tolist(),
        plane_high_nonzero_vectors=np.any(high != 0, -1).sum(-1).tolist(),
        stage_bounds=stage_bounds(2 ** (bits - 1) - 1, 127, tiles.shape[1]),
    )


def evaluate(patches, weights, bias, bits, parent=None):
    regions, channels = patches.shape[:2]
    outputs = len(weights)
    candidate = np.zeros((4 * regions, outputs, 2, 2), np.float32)
    groups = []
    for group, start in enumerate(range(0, channels, 256)):
        source = encode_source(patches[:, start : start + 256], bits)
        weight = encode_rows(weights[:, start : start + 256], "linear")
        tiles = windows(source.codes)
        integer = np.empty_like(candidate, dtype=np.int32)
        for first in range(0, outputs, 128):
            last = min(first + 128, outputs)
            integer[:, first:last] = direct_oracle(
                tiles, weight.codes[first:last], bits
            )
        if parent is not None:
            np.testing.assert_array_equal(
                integer, parent["integer_group_outputs"][group]
            )
            np.testing.assert_array_equal(source.steps, parent["source_steps"][group])
            np.testing.assert_array_equal(weight.steps, parent["weight_steps"][group])
        candidate += scale_steps(integer, np.repeat(source.steps, 4), weight.steps)
        statistics = source_digit_statistics(tiles, bits)
        # Presence-only forced-F2 obligations, not an actual digit execution.
        transformed_weight = transform_weights(weight.codes, factor_endpoints=True)
        high = np.where(
            np.abs(transformed_weight) > 127, (transformed_weight + 64) // 128, 0
        )
        weight_parts = (transformed_weight - 128 * high, high)
        pair_counts = np.zeros((2, 2), np.int64)
        source_rows = [
            statistics["plane_low_nonzero_vectors"],
            statistics["plane_high_nonzero_vectors"],
        ]
        for plane in range(16):
            for first in range(0, outputs, 128):
                for right, part in enumerate(weight_parts):
                    if np.any(part[plane, :, first : first + 128]):
                        for left in range(2):
                            pair_counts[left, right] += source_rows[left][plane]
        groups.append(
            dict(
                group=group,
                source_code_identity=array_identity(source.codes),
                source_step_identity=array_identity(source.steps),
                weight_code_identity=array_identity(weight.codes),
                weight_step_identity=array_identity(weight.steps),
                integer_output_identity=array_identity(integer),
                source_minimum_step_clamped_groups=source.minimum_step_clamped_groups,
                forced_f2_presence_digit_pair_vectors=pair_counts.tolist(),
                **statistics
            )
        )
    candidate = assemble_tiles(candidate, regions)
    if bias is not None:
        candidate += bias[None, :, None, None]
    if parent is not None:
        np.testing.assert_array_equal(candidate, parent["group_retired_fp32"])
    return candidate, groups
