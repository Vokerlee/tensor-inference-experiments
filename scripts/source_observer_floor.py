"""Fixed synthetic source-information diagnostics; no deployed observer GEMM."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import permutations
import math
import struct

import numpy as np


C = Fraction(1, 256)
EPSILON = Fraction(1, 128)
ALPHA = 1 - 2 * EPSILON - EPSILON**2
STEP = Fraction(1, 64)
MODES = ("gradual", "flush")


def rational(value):
    value = Fraction(value)
    return [value.numerator, value.denominator]


def power(exponent):
    return Fraction(2**exponent) if exponent >= 0 else Fraction(1, 2**-exponent)


def exponent(value):
    result = value.numerator.bit_length() - value.denominator.bit_length()
    return result - (value < power(result))


def binary64_word(value):
    return struct.pack(">d", float(value)).hex()


def bf16_word(value, mode):
    """Round the binary64 value directly, without an intermediate binary32."""
    if mode not in MODES or not math.isfinite(value) or abs(value) > 2:
        raise ValueError("a finite diagnostic operand and declared mode are required")
    sign = int(math.copysign(1, value) < 0) << 15
    magnitude = abs(Fraction.from_float(float(value)))
    if not magnitude:
        return sign
    exp = max(exponent(magnitude), -126)
    rounded = round(magnitude / power(exp - 7)) * power(exp - 7)
    if not rounded:
        return sign
    if rounded < power(-126):
        word = int(rounded / power(-133))
    else:
        exp = exponent(rounded)
        word = ((exp + 127) << 7) | (int(rounded / power(exp - 7)) - 128)
    return sign | (0 if mode == "flush" and word < 128 else word)


def bf16_value(word):
    exp, mantissa = (word >> 7) & 255, word & 127
    if exp == 255:
        raise ValueError("nonfinite BF16 word")
    value = mantissa * power(-133) if not exp else (128 + mantissa) * power(exp - 134)
    return -value if word & 0x8000 else value


@dataclass(frozen=True)
class Receiver:
    name: str
    weights: tuple[tuple[int, ...], ...]

    @property
    def n(self):
        return len(self.weights[0])

    @property
    def p(self):
        return len(self.weights)


def receivers():
    return (
        Receiver("common-column", ((1, 1, 1),)),
        Receiver("selector", ((0, 0, 2),)),
        Receiver("contrast", ((1, -1, 0),)),
        Receiver("two-selectors", ((1, 0, 0, 0), (0, 1, 0, 0))),
        Receiver("identity", tuple(tuple(int(i == j) for j in range(4)) for i in range(4))),
        Receiver("signed-six", ((1, 0, -1, 2, 0, 1), (0, 1, 1, 0, -2, 1), (1, -1, 0, 1, 1, 0))),
        Receiver("native-width-selector", tuple(tuple(int(i == j) for j in range(255)) for i in range(128))),
    )


def descriptor(receiver):
    squares = sum(value * value for row in receiver.weights for value in row)
    row_squares = sum(sum(row)**2 for row in receiver.weights)
    centered = Fraction(receiver.n * squares - row_squares, receiver.n)
    rank = receiver.p if receiver.p <= receiver.n - 2 else None
    defect = None
    if rank is not None:
        factor = 2 * (Fraction(1, rank) - Fraction(1, receiver.n - 1)) / min(2 * rank, receiver.n - 1)
        defect = centered**2 * factor
    return {
        "weight_square_sum": squares,
        "row_sum_square_sum": row_squares,
        "centered_energy": rational(centered),
        "rank_upper": rank,
        "defect_floor_squared": None if defect is None else rational(defect),
        "information_floor_squared": None if defect is None else rational(C**4 * ALPHA**2 * defect / 4),
    }


def proposal(receiver):
    if receiver.n == 255:
        permutation = list(range(255))
        permutation[0], permutation[128] = permutation[128], permutation[0]
        direction = np.zeros(255, dtype=np.float64)
        direction[0] = 1
        return permutation, direction, {"kind": "prescribed-exchange", "permutations": 1}
    weights = np.array(receiver.weights, dtype=np.float64)
    gram = weights.T @ weights
    best = -1.0
    for ordering in permutations(range(receiver.n)):
        values, vectors = np.linalg.eigh(gram - gram[np.ix_(ordering, ordering)])
        index = int(np.argmax(np.abs(values)))
        score = float(abs(values[index]))
        if score > best:
            best, chosen, direction = score, list(ordering), vectors[:, index].copy()
    return chosen, direction, {
        "kind": "offline-fp64-proposal-only", "permutations": math.factorial(receiver.n),
        "uncertified_defect_estimate": best,
    }


def energy(weights, values):
    return sum(sum(Fraction(w) * x for w, x in zip(row, values))**2 for row in weights)


def record(receiver):
    ordering, direction, search = proposal(receiver)
    scaled = [float(C) * float(value) for value in direction]
    static = descriptor(receiver)
    outcomes = []
    for mode in MODES:
        first = [bf16_word(value, mode) for value in scaled]
        second = [0] * receiver.n
        for i, destination in enumerate(ordering):
            second[destination] = first[i]
        values_a, values_b = [list(map(bf16_value, words)) for words in (first, second)]
        energies = [energy(receiver.weights, values) for values in (values_a, values_b)]
        half_gap_squared = ((energies[0] - energies[1]) / 2)**2
        floor = static["information_floor_squared"]
        codes = [[min(127, max(-127, round(value / STEP))) for value in values] + [64]
                 for values in (values_a, values_b)]
        outcomes.append({
            "mode": mode, "source_a": first + [0x3F80], "source_b": second + [0x3F80],
            "codes": codes, "energies": list(map(rational, energies)),
            "half_gap_squared": rational(half_gap_squared),
            "free_norm_squared": rational(sum(value**2 for value in values_a)),
            "floor_realized": None if floor is None else half_gap_squared >= Fraction(*floor),
        })
    return {
        "name": receiver.name, "n": receiver.n, "p": receiver.p,
        "descriptor": static, "proposal": search, "permutation": ordering,
        "direction_binary64": [binary64_word(value) for value in direction],
        "scaled_binary64": [binary64_word(value) for value in scaled], "outcomes": outcomes,
    }


def codec_controls():
    values = [0.0, -0.0]
    positive = [power(-135), power(-134), power(-133), 3 * power(-134),
                power(-126) - power(-134), power(-126),
                1 - power(-9), 1 + power(-8), 1 + 3 * power(-8),
                1 + power(-8) + power(-30)]
    values.extend(float(sign * value) for value in positive for sign in (1, -1))
    return [{"input_binary64": binary64_word(value), "mode": mode,
             "bf16_word": bf16_word(value, mode)} for value in values for mode in MODES]
