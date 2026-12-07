"""Strong post-F2 controls with one wide operand and two full-signed INT8 dots.

Balanced radix256 permits symmetric wide codes through32639, not the complete
INT16 range. Existing symmetric-INT8/radix128 executors remain unchanged. Actual
SGEMM reference dots are exact integer oracles here, not target timing models.
"""

import numpy as np

from array_evidence_audit import array_identity
from winograd_precision_control import Encoding


CASES = {"a14w8": (8191, 127), "a32639w8": (32639, 127), "a8w32639": (127, 32639)}


def encode_limit(values, limit):
    if (
        limit not in (127, 8191, 32639)
        or type(limit) is not int
        or values.dtype != np.float32
        or values.ndim < 2
        or min(values.shape) < 1
        or not np.isfinite(values).all()
    ):
        raise ValueError(
            "finite FP32 rows and explicit supported symmetric code limit required"
        )
    maximum = np.max(np.abs(values), axis=-1)
    ideal = np.where(maximum > 0, maximum.astype(np.float64) / limit, 1)
    steps = ideal.astype(np.float32)
    steps = np.where(
        steps.astype(np.float64) < ideal, np.nextafter(steps, np.float32(np.inf)), steps
    )
    if (
        not np.isfinite(steps).all()
        or np.any(steps < np.finfo(np.float32).tiny)
        or np.any(steps.astype(np.float64) * limit < maximum)
    ):
        raise ValueError("finite normal containing FP32 step required")
    codes = np.rint(values / steps[..., None]).astype(np.int32)
    assert np.abs(codes).max(initial=0) <= limit
    return Encoding(codes, steps)


def split256(values):
    if (
        values.dtype != np.int32
        or np.abs(values.astype(np.int64)).max(initial=0) > 32639
    ):
        raise ValueError("INT32 values in the declared symmetric32639 range required")
    high = (values + 128) // 256
    low = values - 256 * high
    assert min(low.min(initial=0), high.min(initial=0)) >= -128
    assert max(low.max(initial=0), high.max(initial=0)) <= 127
    return low.astype(np.int8), high.astype(np.int8)


def full_signed_dot(lhs, rhs):
    if (
        lhs.dtype != np.int8
        or rhs.dtype != np.int8
        or lhs.ndim != 2
        or rhs.ndim != 2
        or min(*lhs.shape, *rhs.shape) < 1
        or not 1 <= lhs.shape[1] == rhs.shape[0] <= 256
        or rhs.shape[1] > 128
    ):
        raise ValueError("full signed INT8 matrices in one K256/N128 group required")
    # Sum of absolute products <=128**2*256=4194304 <2**24.
    result = lhs.astype(np.float32) @ rhs.astype(np.float32)
    assert np.isfinite(result).all() and np.equal(result, np.rint(result)).all()
    return result.astype(np.int32)


def digit_product(lhs, rhs, limits):
    if (
        tuple(limits) not in CASES.values()
        or lhs.dtype != np.int32
        or rhs.dtype != np.int32
        or lhs.ndim != 3
        or rhs.ndim != 3
        or lhs.shape[0] != rhs.shape[0]
        or min(*lhs.shape, *rhs.shape) < 1
        or not 1 <= lhs.shape[2] == rhs.shape[1] <= 256
        or np.abs(lhs.astype(np.int64)).max() > limits[0]
        or np.abs(rhs.astype(np.int64)).max() > limits[1]
    ):
        raise ValueError(
            "one supported wide operand and one symmetric INT8 operand required"
        )
    left, right = split256(lhs), split256(rhs)
    output = np.zeros((lhs.shape[0], lhs.shape[1], rhs.shape[2]), np.int32)
    pairs = np.zeros((2, 2), np.int64)
    banks = 0
    # Worst weighted two-term absolute sum: (128*127+256*127**2)*K <2**31.
    assert (128 * 127 + 256 * 127**2) * lhs.shape[2] < 2**31
    for plane in range(lhs.shape[0]):
        present = [np.flatnonzero(np.any(part[plane] != 0, axis=-1)) for part in left]
        for start in range(0, rhs.shape[2], 128):
            end = min(start + 128, rhs.shape[2])
            for right_part, kernel in enumerate(right):
                w = kernel[plane, :, start:end]
                if not np.any(w):
                    continue
                banks += 32768
                for left_part, operand in enumerate(left):
                    active = present[left_part]
                    if not len(active):
                        continue
                    assert left_part + right_part <= 1
                    value = full_signed_dot(operand[plane, active], w)
                    output[plane, active, start:end] += value * np.int32(
                        256 ** (left_part + right_part)
                    )
                    pairs[left_part, right_part] += len(active)
    # Offline assertion only; never a receiving product used by a controller.
    np.testing.assert_array_equal(
        output, lhs.astype(np.float64) @ rhs.astype(np.float64)
    )
    return output, dict(
        issued_vectors=int(pairs.sum()),
        digit_pair_vectors=pairs.tolist(),
        prepared_digit_bank_bytes=banks,
        integer_group_values_checked=output.size,
    )


def evaluate(source, weights, bias, case):
    import torch
    from winograd_error_observer import restore_products

    if case not in CASES:
        raise ValueError("supported one-sided post-transform case required")
    limits = CASES[case]
    accumulated = None
    groups = []
    for start in range(0, source.shape[2], 256):
        left = encode_limit(source[:, :, start : start + 256], limits[0])
        right = encode_limit(
            weights[:, start : start + 256].transpose(0, 2, 1), limits[1]
        )
        rhs = right.codes.transpose(0, 2, 1)
        integer, work = digit_product(left.codes, rhs, limits)
        partial = integer.astype(np.float32) * left.steps[:, :, None]
        partial = partial * right.steps[:, None, :]
        accumulated = partial if accumulated is None else accumulated + partial
        groups.append(
            dict(
                channel_start=start,
                source_codes=array_identity(left.codes),
                weight_codes=array_identity(rhs),
                source_steps=array_identity(left.steps),
                weight_steps=array_identity(right.steps),
                integer_output_identity=array_identity(integer),
                **work
            )
        )
    output = restore_products(torch.from_numpy(accumulated), 2).numpy()
    if bias is not None:
        output += bias[None, :, None, None]
    assert np.isfinite(output).all()
    return output, groups
