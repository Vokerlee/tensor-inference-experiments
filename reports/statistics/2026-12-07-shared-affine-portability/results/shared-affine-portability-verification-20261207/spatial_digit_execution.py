"""Bounded INT32 execution of exact digit-F2 with actual row compaction.

NumPy SGEMM is an exact-integer dot oracle for symmetric INT8 and K<=256:
every product and partial sum is representable in ordinary binary32. Its CPU
duration is not an accelerator timing model. All digit combinations are charged;
selection uses operand presence, never a speculative receiving matrix product.
"""

from dataclasses import dataclass

import numpy as np

from probe_spatial_affine_winograd import direct_vectors
from spatial_affine_winograd import (
    A,
    ENDPOINT_FACTORS,
    SOURCE_MODES,
    recode,
    split_codes,
    transform_source,
    transform_weights,
)


def dot_i8(lhs, rhs):
    """One actual SGEMM call, returned as INT32 under the declared dot contract."""
    if (
        lhs.dtype != np.int8
        or rhs.dtype != np.int8
        or lhs.ndim != 2
        or rhs.ndim != 2
        or lhs.shape[1] != rhs.shape[0]
        or not 1 <= lhs.shape[1] <= 256
        or not 1 <= rhs.shape[1] <= 128
        or np.any(lhs == -128)
        or np.any(rhs == -128)
    ):
        raise ValueError("symmetric INT8 matrices with one K256/N128 window required")
    result = lhs.astype(np.float32) @ rhs.astype(np.float32)
    if not np.isfinite(result).all() or not np.equal(result, np.rint(result)).all():
        raise ValueError("the FP32 dot provider violated the integer-output contract")
    return result.astype(np.int32)


def im2col(source):
    """[M,C,4,4] -> [4M,9C], output-major with tap-major live channels."""
    return (
        np.stack(
            [source[:, :, y : y + 3, x : x + 3] for y in range(2) for x in range(2)],
            axis=1,
        )
        .transpose(0, 1, 3, 4, 2)
        .reshape(len(source) * 4, -1)
    )


def direct_partials(source, weights):
    """Yield exact physical-K partials and issued active source-vector counts.

    Nine live taps are concatenated before padding. Every returned array has
    shape [M,N,2,2]; an inactive source row issues no dot. Prepared weight-zero
    bypass is deliberately not added to the earlier direct comparator.
    """
    if (
        source.dtype != np.int8
        or weights.dtype != np.int8
        or source.ndim != 4
        or weights.ndim != 4
        or source.shape[-2:] != (4, 4)
        or weights.shape[-2:] != (3, 3)
        or min(source.shape) < 1
        or min(weights.shape) < 1
        or not 1 <= weights.shape[1] == source.shape[1] <= 256
        or weights.shape[0] > 128
        or np.any(source == -128)
        or np.any(weights == -128)
    ):
        raise ValueError("one symmetric INT8 source/kernel K256/N128 group required")
    operand = im2col(source)
    kernel = weights.transpose(2, 3, 1, 0).reshape(-1, len(weights))
    for start in range(0, operand.shape[1], 256):
        lhs, rhs = operand[:, start : start + 256], kernel[start : start + 256]
        active = np.flatnonzero(np.any(lhs != 0, axis=1))
        partial = np.zeros((len(operand), len(weights)), np.int32)
        if len(active):
            partial[active] = dot_i8(lhs[active], rhs)
        yield partial.reshape(len(source), 2, 2, len(weights)).transpose(
            0, 3, 1, 2
        ), len(active)


def direct_outputs(source, weights):
    """Integer reduction before one group-scale retirement, not FP32 prefixes."""
    result = np.zeros((len(source), len(weights), 2, 2), np.int32)
    vectors = 0
    for partial, active in direct_partials(source, weights):
        result += partial
        vectors += active
    return result, vectors


@dataclass(frozen=True)
class PreparedWeights:
    original: np.ndarray
    digits: tuple[np.ndarray, np.ndarray]
    sums: np.ndarray
    presence: np.ndarray


def prepare(weights):
    if weights.shape[1] > 256 or weights.shape[0] > 128:
        raise ValueError("one live K<=256/N<=128 group required")
    transformed = transform_weights(weights, factor_endpoints=True)
    digits = split_codes(transformed)
    return PreparedWeights(
        weights,
        digits,
        transformed.sum(1, dtype=np.int32),
        np.array([np.any(part != 0, axis=(1, 2)) for part in digits]).T,
    )


def evaluate(source, weights, *, source_mode="none", force_direct=False):
    """Execute digit products on selected rows, identical-code direct otherwise.

    Returns the exact integer group output and actual issued-vector counters.
    Integer reconstruction precedes the inverse; it is not performed in FP32.
    Only source offsets are supported here. Arbitrary prepared weight offsets
    remain in the separate range/INT64 audit, not this implementation.
    """
    if source_mode not in SOURCE_MODES or source.shape[1] != weights.original.shape[1]:
        raise ValueError(
            "supported source recoding and matching live channels required"
        )
    transformed = transform_source(source)
    source_plan = recode(transformed, axis=2, mode=source_mode)
    digits = split_codes(source_plan.centered)
    presence = np.array([np.any(part != 0, axis=2) for part in digits]).transpose(
        1, 2, 0
    )
    candidate = presence.sum(-1).T @ weights.presence.sum(-1)
    direct = direct_vectors(source)
    selected = (candidate < direct) & (not force_direct)
    fast = np.flatnonzero(selected)
    slow = np.flatnonzero(~selected)
    output = np.empty((len(source), len(weights.original), 2, 2), np.int32)
    charged = np.zeros((2, 2), np.int64)
    correction_vectors = 0
    if len(fast):
        products = np.zeros((16, len(fast), len(weights.original)), np.int32)
        for plane in range(16):
            for left in range(2):
                active = np.flatnonzero(presence[plane, fast, left])
                if not len(active):
                    continue
                for right in range(2):
                    if not weights.presence[plane, right]:
                        continue
                    partial = dot_i8(
                        digits[left][plane, fast[active]], weights.digits[right][plane]
                    )
                    products[plane, active] += partial * np.int32(128 ** (left + right))
                    charged[left, right] += len(active)
            offsets = source_plan.offsets[plane, fast].astype(np.int32)
            active = np.flatnonzero(offsets != 0)
            if len(active):
                products[plane, active] += (
                    offsets[active, None] * weights.sums[plane, None]
                )
                correction_vectors += len(active)
        products *= ENDPOINT_FACTORS[:, None, None].astype(np.int32)
        grid = products.reshape(4, 4, len(fast), len(weights.original)).transpose(
            2, 3, 0, 1
        )
        inverse = A.astype(np.int32)
        numerator = inverse @ grid @ inverse.T
        if np.any(numerator % 4):
            raise ValueError("integer F2 numerator is not divisible by four")
        output[fast] = numerator // 4
    fallback_vectors = 0
    if len(slow):
        output[slow], fallback_vectors = direct_outputs(source[slow], weights.original)
    vectors = int(charged.sum()) + fallback_vectors
    assert vectors == int(np.where(selected, candidate, direct).sum())
    return output, dict(
        direct_vectors=int(direct.sum()),
        issued_vectors=vectors,
        saved_vectors=int(direct.sum()) - vectors,
        fast_rows=len(fast),
        fallback_rows=len(slow),
        digit_pair_vectors=charged.tolist(),
        fallback_vectors=fallback_vectors,
        source_offset_vector_multiplications=correction_vectors,
        source_offset_physical_scalar_lanes=correction_vectors * 128,
        fast_inverse_physical_scalar_additions=len(fast) * 24 * 128,
        reconstructed_dtype=str(output.dtype),
    )


def assemble_tiles(values, regions):
    """Region-major TL/TR/BL/BR [4R,N,2,2] -> [R,N,4,4]."""
    if (
        values.ndim != 4
        or values.shape[0] != 4 * regions
        or values.shape[-2:] != (2, 2)
    ):
        raise ValueError("four ordered2x2 subtiles per region required")
    return (
        values.reshape(regions, 2, 2, values.shape[1], 2, 2)
        .transpose(0, 3, 1, 4, 2, 5)
        .reshape(regions, values.shape[1], 4, 4)
    )
