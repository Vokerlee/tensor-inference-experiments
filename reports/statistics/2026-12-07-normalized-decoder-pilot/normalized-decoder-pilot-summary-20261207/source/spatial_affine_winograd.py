"""Integer F2 recoding with explicit scalar/vector affine corrections.

The filtering and affine identities are established. This NumPy reference
tests representability of *unchanged* source/weight codes, not a new identity
or hardware execution time. All nine weight taps must share a scale inside
each physical reduction group and output column; source pixels must share
a scale inside each source region/reduction group. There is no requantization.
"""

from dataclasses import dataclass

import numpy as np


B = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], np.int32)
H = np.array([[2, 0, 0], [1, 1, 1], [1, -1, 1], [0, 0, 2]], np.int32)
A = np.array([[1, 1, 1, 0], [0, 1, -1, -1]], np.int64)
SOURCE_MODES = ("none", "dc", "planes")
ENDPOINT_FACTORS = np.outer([2, 1, 1, 2], [2, 1, 1, 2]).reshape(16)


def _codes(values, extent):
    values = np.asarray(values)
    if (
        values.dtype != np.int8
        or values.ndim != 4
        or values.shape[-2:] != (extent, extent)
        or min(values.shape) < 1
        or np.any(values == -128)
    ):
        raise ValueError(
            "nonempty symmetric INT8 [rows,channels,extent,extent] required"
        )
    return values.astype(np.int32)


def transform_source(codes):
    """[M,C,4,4] -> [16,M,C]; exact additions in INT32."""
    result = B @ _codes(codes, 4) @ B.T
    return result.transpose(2, 3, 0, 1).reshape(16, *result.shape[:2])


def transform_weights(codes, *, factor_endpoints=False):
    """[N,C,3,3] -> [16,C,N]; twice-scaled G on each axis.

    H=diag(2,2,2,2)G, so the final inverse numerator is divided by four.
    Each transformed weight is bounded by 9*127 before recentering.
    """
    result = H @ _codes(codes, 3) @ H.T
    result = result.transpose(2, 3, 1, 0).reshape(16, result.shape[1], result.shape[0])
    if factor_endpoints:
        # A stronger known basis: do not spend operand range on common2/4.
        assert not np.any(result % ENDPOINT_FACTORS[:, None, None])
        result = (result // ENDPOINT_FACTORS[:, None, None]).astype(np.int32)
    return result


def split_codes(values):
    """Exact bounded INT8 low/high digits; high is absent for ordinary INT8.

    value=low+128*high. Only overflowing entries receive a high digit.
    This is established multiword arithmetic, not a novelty claim. A matrix
    product can require up to four digit products, which must be charged.
    """
    values = np.asarray(values)
    if values.dtype != np.int32 or np.any(np.abs(values.astype(np.int64)) > 1143):
        raise ValueError("bounded INT32 transform values required")
    high = np.where(np.abs(values) > 127, (values + 64) // 128, 0)
    low = values - 128 * high
    assert np.abs(low).max(initial=0) <= 127 and np.abs(high).max(initial=0) <= 127
    return low.astype(np.int8), high.astype(np.int8)


@dataclass(frozen=True)
class Recoding:
    centered: np.ndarray
    offsets: np.ndarray
    eligible: np.ndarray
    sums: np.ndarray
    original_sums: np.ndarray


def recode(transformed, *, axis, mode="planes"):
    """Choose integer midpoints only for overflowing planes, with no clipping.

    ``axis`` is the live channel/reduction dimension; callers slice away
    padding before this operation. DC-only source recoding changes plane5:
    subtracting o from a complete 4x4 source changes only that plane by 4o.
    Here its offset may be any integer; the general plane correction is used,
    so no divisibility by four is assumed. The guard checks every plane.
    """
    transformed = np.asarray(transformed)
    if (
        transformed.dtype != np.int32
        or transformed.ndim != 3
        or transformed.shape[0] != 16
        or min(transformed.shape) < 1
        or axis not in (1, 2)
        or mode not in SOURCE_MODES
        or np.any(np.abs(transformed.astype(np.int64)) > 1143)
    ):
        raise ValueError(
            "bounded INT32 sixteen-plane tensor and supported recoding required"
        )
    low, high = transformed.min(axis), transformed.max(axis)
    offsets = (low + high) // 2
    offsets[(low >= -127) & (high <= 127)] = 0
    if mode == "none":
        offsets[:] = 0
    elif mode == "dc":
        offsets[np.arange(16) != 5] = 0
    centered = transformed - np.expand_dims(offsets, axis)
    return Recoding(
        centered,
        offsets,
        (np.abs(centered) <= 127).all(axis).all(0),
        centered.sum(axis, dtype=np.int64),
        transformed.sum(axis, dtype=np.int64),
    )


def exact_outputs(
    source,
    weight,
    *,
    source_mode="planes",
    weight_mode="planes",
    factor_endpoints=False
):
    """Offline INT64 oracle for one live K<=256, N<=128 reduction window.

    The deployed graph would use one INT8 dot per plane and, when needed,
    a*sum(original_weight) + b*sum(centered_source), not another matrix
    multiplication. INT64 here establishes an integer-value identity only;
    it does not promise FP32 accumulation order or floating bit identity.
    """
    if (
        source.shape[1] != weight.shape[1]
        or source.shape[1] > 256
        or weight.shape[0] > 128
    ):
        raise ValueError("one common physical K<=256 and N<=128 required")
    lhs = recode(transform_source(source), axis=2, mode=source_mode)
    rhs = recode(
        transform_weights(weight, factor_endpoints=factor_endpoints),
        axis=1,
        mode=weight_mode,
    )
    if not lhs.eligible.all() or not rhs.eligible.all():
        raise ValueError(
            "transformed operands exceed symmetric INT8; direct fallback required"
        )
    core = lhs.centered.astype(np.int64) @ rhs.centered.astype(np.int64)
    source_correction = lhs.offsets[..., None] * rhs.original_sums[:, None, :]
    weight_correction = lhs.sums[..., None] * rhs.offsets[:, None, :]
    products = core + source_correction + weight_correction
    if factor_endpoints:
        products *= ENDPOINT_FACTORS[:, None, None]
    grid = products.reshape(4, 4, source.shape[0], weight.shape[0]).transpose(
        2, 3, 0, 1
    )
    numerator = A @ grid @ A.T
    if np.any(numerator % 4):
        raise AssertionError("exact F2 numerator must be divisible by four")
    return numerator // 4, {
        "core": core,
        "source_correction": source_correction,
        "weight_correction": weight_correction,
    }
