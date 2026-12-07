"""Established exact dyadic normalization controls, not a new codec.

Integer OR/trailing-zero reduction and FP32 bit decoding expose the same exact
numeric lattice. Signed zero is canonicalized; FP32 storage bits are not preserved.
Only the declared symmetric32639 integer domain is supported by this reference.
"""

import numpy as np


def trailing_zeros(values):
    if values.dtype != np.uint32:
        raise ValueError("UINT32 bit words required")
    shifted = values.copy()
    count = np.zeros(values.shape, np.int32)
    for width in (16, 8, 4, 2, 1):
        empty = ((shifted & np.uint32((1 << width) - 1)) == 0) & (shifted != 0)
        count += empty.astype(np.int32) * width
        shifted = np.where(empty, shifted >> np.uint32(width), shifted)
    return count


def normalize_integer(codes, exponents):
    if (
        codes.dtype != np.int32
        or codes.ndim != 3
        or min(codes.shape) < 1
        or codes.shape[2] % 256
        or exponents.dtype != np.int32
        or exponents.shape != (codes.shape[0], codes.shape[1], codes.shape[2] // 256)
        or np.abs(codes.astype(np.int64)).max() > 32639
        or np.abs(exponents.astype(np.int64)).max() > 1000
    ):
        raise ValueError(
            "bounded plane/window/K256 integer codes and exponent metadata required"
        )
    grouped = codes.reshape(*codes.shape[:2], -1, 256)
    bits = np.bitwise_or.reduce(np.abs(grouped).astype(np.uint32), axis=-1)
    shifts = trailing_zeros(bits)
    result = np.right_shift(grouped, shifts[..., None]).reshape(codes.shape)
    reference = np.where(bits != 0, exponents + shifts, 0).astype(np.int32)
    values, counts = np.unique(shifts, return_counts=True)
    return (
        result,
        reference,
        dict(
            rows=bits.size,
            zero_rows=int(np.count_nonzero(bits == 0)),
            rows_with_removed_common_bits=int(np.count_nonzero(shifts)),
            common_shift_histogram={
                str(int(k)): int(v) for k, v in zip(values, counts)
            },
            input_code_values=codes.size,
        ),
    )


def encode_float_exact(values):
    """One last-axis vector; fail when exact packing needs a wider integer.

    FP32 mantissas and their least-significant nonzero exponents define the
    canonical odd integer lattice. No approximate rounding or saturation occurs.
    """
    if (
        values.dtype != np.float32
        or values.ndim < 2
        or min(values.shape) < 1
        or not np.isfinite(values).all()
    ):
        raise ValueError("finite nonempty FP32 vectors required")
    words = values.view(np.uint32)
    field = (words >> np.uint32(23)) & np.uint32(255)
    fraction = words & np.uint32(0x7FFFFF)
    mantissa = fraction | np.where(field != 0, np.uint32(1 << 23), np.uint32(0))
    active = mantissa != 0
    shift = trailing_zeros(mantissa)
    odd = np.right_shift(mantissa, shift.astype(np.uint32)).astype(np.int64)
    least = np.where(field != 0, field.astype(np.int32) - 150, -149) + shift
    reference = np.where(active, least, 10000).min(-1)
    reference = np.where(active.any(-1), reference, 0).astype(np.int32)
    alignment = np.where(active, least - reference[..., None], 0)
    if np.any(alignment > 14):
        raise ValueError("exact FP32 vector exceeds the symmetric32639 codec domain")
    magnitude = np.left_shift(odd, alignment)
    if magnitude.max(initial=0) > 32639:
        raise ValueError("exact FP32 vector exceeds the symmetric32639 codec domain")
    codes = np.where(words >> np.uint32(31), -magnitude, magnitude).astype(np.int32)
    np.testing.assert_array_equal(
        np.ldexp(codes.astype(np.float32), reference[..., None]), values
    )
    return codes, reference


def encode_float_groups(values):
    if values.ndim != 3:
        raise ValueError("plane/window/channel FP32 coefficients required")
    codes = np.empty(values.shape, np.int32)
    refs = []
    for first in range(0, values.shape[2], 256):
        code, exponent = encode_float_exact(values[:, :, first : first + 256])
        codes[:, :, first : first + 256] = code
        refs.append(exponent)
    return codes, np.stack(refs, axis=-1)
