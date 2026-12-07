"""Post-transform F2 precision controls with executed INT8 digit products.

Source ranges are current, weight ranges prepared, independently per coordinate
and K256 group. This extends an established linear8 control, not a new quantizer.
Validation dots are offline checks; no receiving product selects runtime work.
"""

from dataclasses import dataclass

import numpy as np

from array_evidence_audit import array_identity


@dataclass(frozen=True)
class Encoding:
    codes: np.ndarray
    steps: np.ndarray


def encode(values: np.ndarray, bits: int) -> Encoding:
    """Last-axis FP32 absmax, containing FP32 step and nearest-even codes.

    The step rounds absmax/(2**(bits-1)-1) upward if its nearest FP32 value
    rounds downward. This matches the established linear8 normal-scale control.
    Zero rows use one; subnormal steps are outside this particular contract.
    """
    if (
        type(bits) is not int
        or bits not in (8, 9, 10)
        or values.dtype != np.float32
        or values.ndim < 2
        or min(values.shape) < 1
        or not np.isfinite(values).all()
    ):
        raise ValueError("nonempty finite FP32 rows and precision8/9/10 required")
    limit = 2 ** (bits - 1) - 1
    maximum = np.max(np.abs(values), axis=-1)
    ideal = np.where(maximum > 0, maximum.astype(np.float64) / limit, 1)
    steps = ideal.astype(np.float32)
    steps = np.where(
        steps.astype(np.float64) < ideal,
        np.nextafter(steps, np.float32(np.inf)),
        steps,
    )
    if (
        not np.isfinite(steps).all()
        or np.any(steps < np.finfo(np.float32).tiny)
        or np.any(steps.astype(np.float64) * limit < maximum)
    ):
        raise ValueError("finite normal containing FP32 steps required")
    codes = np.rint(values / steps[..., None]).astype(np.int32)
    assert np.abs(codes).max(initial=0) <= limit
    return Encoding(codes, steps)


def coefficients(patches: np.ndarray, weights: np.ndarray):
    """Reuse the historical FP32 transforms and four-subtile ordering."""
    import torch
    from winograd_error_observer import subtile_inputs
    from winograd_reference import transform_weights, transforms

    scheme = transforms(2, dtype=torch.float32)
    source = subtile_inputs(torch.from_numpy(patches), 2).numpy()
    weight = transform_weights(torch.from_numpy(weights), scheme).numpy()
    return source, weight


def digit_product(lhs: np.ndarray, rhs: np.ndarray):
    """One K<=256 group; output panels are physical N<=128 windows.

    Each code is within [-511,511], so a complete group dot is bounded by
    511**2*256 < 2**31. Low/high reconstruction is INT32, before FP32 scaling.
    Source row and prepared weight-part zero skipping are both included.
    """
    from spatial_affine_winograd import split_codes
    from spatial_digit_execution import dot_i8

    if (
        lhs.dtype != np.int32
        or rhs.dtype != np.int32
        or lhs.ndim != 3
        or rhs.ndim != 3
        or lhs.shape[0] != rhs.shape[0]
        or lhs.shape[2] != rhs.shape[1]
        or min(*lhs.shape, *rhs.shape) < 1
        or not 1 <= lhs.shape[2] <= 256
        or max(np.abs(lhs).max(), np.abs(rhs).max()) > 511
    ):
        raise ValueError("bounded INT32 plane matrices and one K256 group required")
    left = split_codes(lhs)
    right = split_codes(rhs)
    output = np.zeros((lhs.shape[0], lhs.shape[1], rhs.shape[2]), np.int32)
    pairs = np.zeros((2, 2), np.int64)
    banks = 0
    panels = []
    for plane in range(lhs.shape[0]):
        presence = [np.any(part[plane] != 0, axis=-1) for part in left]
        for start in range(0, rhs.shape[2], 128):
            end = min(start + 128, rhs.shape[2])
            issued = np.zeros((2, 2), np.int64)
            for high_w, weight in enumerate(right):
                kernel = weight[plane, :, start:end]
                if not np.any(kernel):
                    continue
                banks += 256 * 128
                for high_a, source in enumerate(left):
                    active = np.flatnonzero(presence[high_a])
                    if not len(active):
                        continue
                    partial = dot_i8(source[plane, active], kernel)
                    output[plane, active, start:end] += partial * np.int32(
                        128 ** (high_a + high_w)
                    )
                    issued[high_a, high_w] = len(active)
            pairs += issued
            panels.append(
                dict(
                    plane=plane, output_start=start, digit_pair_vectors=issued.tolist()
                )
            )
    # Independent wide dot is an offline arithmetic assertion, never a selector.
    reference = lhs.astype(np.float64) @ rhs.astype(np.float64)
    assert np.array_equal(output, reference)
    return output, dict(
        issued_vectors=int(pairs.sum()),
        digit_pair_vectors=pairs.tolist(),
        dense_one_digit_vectors=lhs.shape[0]
        * lhs.shape[1]
        * ((rhs.shape[2] + 127) // 128),
        prepared_digit_bank_bytes=banks,
        integer_group_values_checked=output.size,
        panels=panels,
    )


def evaluate(source, weights, bias, *, activation_bits, weight_bits):
    """Scale each integer plane/group, sum groups, then perform the FP32 inverse."""
    import torch
    from winograd_error_observer import restore_products

    if (
        source.ndim != 3
        or weights.ndim != 3
        or source.shape[0] != 16
        or weights.shape[0] != 16
        or source.shape[2] != weights.shape[1]
        or source.shape[1] % 4
    ):
        raise ValueError(
            "F2 transformed source/weights with four-subtile rows required"
        )
    accumulated = None
    source_steps, weight_steps, groups = [], [], []
    for start in range(0, source.shape[2], 256):
        left = encode(source[:, :, start : start + 256], activation_bits)
        right = encode(weights[:, start : start + 256].transpose(0, 2, 1), weight_bits)
        right_codes = right.codes.transpose(0, 2, 1)
        integer, work = digit_product(left.codes, right_codes)
        partial = integer.astype(np.float32) * left.steps[:, :, None]
        partial = partial * right.steps[:, None, :]
        accumulated = partial if accumulated is None else accumulated + partial
        groups.append(
            dict(
                channel_start=start,
                source_codes=array_identity(left.codes),
                weight_codes=array_identity(right_codes),
                source_steps=array_identity(left.steps),
                weight_steps=array_identity(right.steps),
                **work,
            )
        )
        source_steps.append(left.steps)
        weight_steps.append(right.steps)
    output = restore_products(torch.from_numpy(accumulated), 2).numpy()
    if bias is not None:
        output += bias[None, :, None, None]
    assert np.isfinite(output).all()
    return (
        dict(
            output=output,
            source_steps=np.stack(source_steps),
            weight_steps=np.stack(weight_steps),
        ),
        groups,
    )
