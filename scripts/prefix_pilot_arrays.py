"""Array plumbing and exact-grid helpers for the fixed receiving-profile pilot."""

from hashlib import sha256
import json

import numpy as np

from norm_summary_native import units149


def pad_integer_rows(values, size=128):
    if values.dtype != object or values.shape[0] > size:
        raise ValueError("a bounded exact-integer reduction chunk required")
    result = np.empty((size, *values.shape[1:]), dtype=object)
    result.fill(0)
    result[:values.shape[0]] = values
    return result


def upper_words(exact):
    """Upward conversion of nonnegative exact binary64 values to binary32."""
    exact = np.asarray(exact, dtype=np.float64)
    if np.any(exact < 0) or not np.isfinite(exact).all():
        raise ValueError("finite nonnegative conversion targets required")
    with np.errstate(over="ignore", under="ignore"):
        rounded = exact.astype(np.float32)
    rounded = np.where(rounded.astype(np.float64) < exact,
                       np.nextafter(rounded, np.float32(np.inf)), rounded)
    return rounded.astype(np.float32).view(np.uint32)


def upward_add(left, right):
    a, b = left.view(np.float32).astype(np.float64), right.view(np.float32).astype(np.float64)
    total = a + b
    result = upper_words(total)
    # If two FP32 operands do not sum exactly in binary64, their exponent gap
    # makes the rounded double equal the larger operand, itself an FP32 word.
    # A positive lost addend still requires the next FP32 word upward.
    lost = (total == np.maximum(a, b)) & (np.minimum(a, b) > 0)
    return result + lost.astype(np.uint32)


def tree_sum(words):
    values = words.copy()
    while values.shape[-1] > 1:
        values = upward_add(values[..., ::2], values[..., 1::2])
    return values[..., 0]


def source_statistics(residual):
    if residual.shape != (4, 32, 32, 288):
        raise ValueError("fixed canonical 3x3 source windows required")
    statistics = np.empty((4, 32, 32, 3, 3), dtype=np.uint32)
    for part in range(3):
        values = residual[..., 128 * part:128 * (part + 1)]
        values = np.pad(values, [(0, 0)] * 3 + [(0, 128 - values.shape[-1])])
        magnitudes = upper_words(np.abs(values))
        a = magnitudes.max(axis=-1)
        s = tree_sum(magnitudes)
        decoded = magnitudes.view(np.float32).astype(np.float64)
        square_sum = tree_sum(upper_words(decoded * decoded))
        square_values = square_sum.view(np.float32).astype(np.float64)
        roots = np.sqrt(square_values).astype(np.float32)
        below = roots.astype(np.float64)**2 < square_values
        roots = np.where(below, np.nextafter(roots, np.float32(np.inf)), roots).astype(np.float32)
        statistics[..., part, :] = np.stack((a, s, roots.view(np.uint32)), axis=-1)
    if not np.isfinite(statistics.view(np.float32)).all():
        raise ValueError("source statistic overflow requires a different declared pipeline")
    return statistics


def common_integer_grid(words):
    words = np.asarray(words, dtype=np.uint32)
    signed = [(-1 if word >> 31 else 1) * units149(int(word & 0x7FFFFFFF)) for word in words.flat]
    shift = min(((abs(value) & -abs(value)).bit_length() - 1 for value in signed if value), default=149)
    return np.array([value >> shift for value in signed], dtype=object).reshape(words.shape), shift - 149


def exact_residual_grid(source, reconstructed):
    # Both operands are finite FP32 words, so subtraction here is exact integer
    # arithmetic even when a host floating subtraction would lose a small term.
    a, ea = common_integer_grid(source.view(np.uint32))
    b, eb = common_integer_grid(reconstructed.view(np.uint32))
    exponent = min(ea, eb)
    return a * (1 << (ea - exponent)) - b * (1 << (eb - exponent)), exponent


def bound_three_norms(statistics, norm_words):
    coefficients = statistics[..., [0, 1, 2]].reshape(-1, 3).view(np.float32).astype(np.float64)
    norms = np.array(norm_words, dtype=np.uint32).view(np.float32).astype(np.float64)
    # The product of two finite FP32 operands is exactly representable in FP64,
    # including subnormal FP32 inputs. No reduction is performed in FP64 here.
    bound = None
    for coordinate in range(3):
        products = upper_words(coefficients[:, coordinate, None] * norms[None, :, coordinate])
        bound = products if bound is None else np.minimum(bound, products)
    return bound.max(axis=1)


def vector_record(integers, exponent):
    integers = [int(value) for value in integers]
    largest = max(map(abs, integers), default=0)
    witness = next((index for index, value in enumerate(integers) if abs(value) == largest), 0)
    canonical = json.dumps(dict(exponent=exponent, integers=list(map(str, integers))),
                           sort_keys=True, separators=(",", ":")).encode()
    return dict(exponent=exponent, maximum_integer=str(largest), witness=witness,
                witness_integer=str(integers[witness]), vector_sha256=sha256(canonical).hexdigest())
