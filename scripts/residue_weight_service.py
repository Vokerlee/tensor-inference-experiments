"""Exact compact residue weights and an explicit, unfused vector-ALU graph.

These are specializations of known Winograd/inline-weight/modular arithmetic.
Operation counts describe this graph, not gate area, instructions or NPU time.
Integer arrays use INT64 as an oracle while checking the declared INT32 range.
"""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from residue_winograd_range import MODULI, centered, validate_moduli


@dataclass
class Operations:
    counts: Counter = field(default_factory=Counter)
    absolute_maximum: int = 0

    def record(self, name, result):
        value = np.asarray(result, dtype=np.int64)
        self.counts[name] += value.size
        maximum = int(np.abs(value).max(initial=0))
        self.absolute_maximum = max(self.absolute_maximum, maximum)
        if maximum >= 2**31:
            raise ValueError("this INT32 graph overflowed its declared arithmetic")
        return value

    def add(self, lhs, rhs):
        return self.record("add_sub", lhs + rhs)

    def sub(self, lhs, rhs):
        return self.record("add_sub", lhs - rhs)

    def shift(self, value, bits):
        return self.record("shift", value * 2**bits)


def input_line(value, ops):
    x0, x1, x2, x3, x4, x5 = np.moveaxis(value, -1, 0)
    d02, d42 = ops.sub(x0, x2), ops.sub(x4, x2)
    s12, s34 = ops.add(x1, x2), ops.add(x3, x4)
    d21, d34 = ops.sub(x2, x1), ops.sub(x3, x4)
    t31 = ops.shift(ops.sub(x3, x1), 1)
    return np.stack((ops.add(ops.shift(d02, 2), d42),
                     ops.sub(ops.shift(s12, 2), s34),
                     ops.add(ops.shift(d21, 2), d34),
                     ops.add(t31, d42), ops.sub(d42, t31),
                     ops.sub(ops.sub(x5, x3), ops.shift(t31, 1))), axis=-1)


def weight_line(value, ops):
    x0, x1, x2 = np.moveaxis(value, -1, 0)
    s02 = ops.add(x0, x2)
    t02 = ops.add(x0, ops.shift(x2, 2))
    t1 = ops.shift(x1, 1)
    return np.stack((ops.add(ops.shift(x0, 2), ops.shift(x0, 1)),
                     ops.shift(ops.add(s02, x1), 2),
                     ops.shift(ops.sub(s02, x1), 2),
                     ops.add(t02, t1), ops.sub(t02, t1),
                     ops.add(ops.shift(x2, 4), ops.shift(x2, 3))), axis=-1)


def inverse_line(value, ops):
    x0, x1, x2, x3, x4, x5 = np.moveaxis(value, -1, 0)
    s12, d12 = ops.add(x1, x2), ops.sub(x1, x2)
    s34, d34 = ops.add(x3, x4), ops.sub(x3, x4)
    return np.stack((ops.add(ops.add(x0, s12), s34),
                     ops.add(d12, ops.shift(d34, 1)),
                     ops.add(s12, ops.shift(s34, 2)),
                     ops.add(ops.add(d12, ops.shift(d34, 3)), x5)), axis=-1)


def separable(value, line, ops):
    horizontal = line(value.astype(np.int64), ops)
    vertical = line(np.swapaxes(horizontal, -1, -2), ops)
    return np.swapaxes(vertical, -1, -2)


def compact_weights(weights, modulus):
    """Prepare nine scaled residue values per kernel, not 36 expanded values."""
    validate_moduli((modulus,))
    return centered(weights.astype(np.int64) * pow(576, -1, modulus), modulus)


def expand_weights(compact, modulus, ops):
    transformed = separable(compact, weight_line, ops)
    ops.counts["modulo_wide_to_byte"] += transformed.size
    return centered(transformed, modulus)


def delay_output_modulo(products, modulus, ops):
    """Apply integer inverse before modulo; no rounded floating-point inverse."""
    result = separable(products, inverse_line, ops)
    ops.counts["modulo_wide_to_byte"] += result.size
    return centered(result, modulus)


def folded_modulo(values, modulus):
    """Exact base-256 folding for these near-256 moduli; not the ARM circuit.

    Only the declared signed-32 input range is accepted. A fixed sequence ends
    with a compare/select normalization. Pipeline depth/area are not inferred
    from the iteration count. All stages are retained for independent checks.
    """
    if modulus not in MODULI:
        raise ValueError("this fold is restricted to the four declared moduli")
    value = np.asarray(values, dtype=np.int64)
    if np.any(value < -(2**31)) or np.any(value >= 2**31):
        raise ValueError("signed INT32 input required")
    stages = [value.copy()]
    for _ in range(8):
        value = (value & 255) + (256 - modulus) * (value >> 8)
        stages.append(value.copy())
    if np.any(value < 0) or np.any(value >= 2 * modulus):
        raise ValueError("fold sequence does not meet its normalization range")
    normalized = np.where(value >= modulus, value - modulus, value)
    result = np.where(normalized > modulus // 2, normalized - modulus, normalized)
    return result.astype(np.int8), stages


def fold_interval(lower, upper, modulus):
    """Exact extrema of one fold on an inclusive integer interval.

    Each block of 256 inputs increases by one internally. Its reset is at the
    next block's start, so only the two endpoints and adjacent block edges can
    attain the extrema. This is not an interval assumption about random data.
    """
    if lower > upper or modulus not in MODULI:
        raise ValueError("an ordered interval and a declared modulus are required")
    factor = 256 - modulus
    folded = lambda value: (value & 255) + factor * (value >> 8)
    first, last = folded(lower), folded(upper)
    next_start = ((lower >> 8) + 1) * 256
    previous_end = (upper >> 8) * 256 - 1
    minimum = min(first, folded(next_start)) if next_start <= upper else first
    maximum = max(last, folded(previous_end)) if previous_end >= lower else last
    return minimum, maximum
