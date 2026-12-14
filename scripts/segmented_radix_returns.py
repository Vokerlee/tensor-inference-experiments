"""Exact operand preparation for a segmented, radix-coded FP32 return.

This implements a declared FP8/FP32 software contract, not device timing,
energy, neural accuracy or custom-accelerator conformance. Weight preparation
is separate from current-input encoding and its sufficient safety predicate.
"""

from dataclasses import dataclass
from functools import lru_cache
import math
from types import MappingProxyType
from typing import Mapping, Sequence


NATIVE_K = 256
NATIVE_N = 128
FP32_INTEGER_CAPACITY = 1 << 24


def decode_operand(word: int, format_name: str, *, ftz: bool = False) -> float | None:
    fraction_bits, bias = {"e4m3fn": (3, 7), "e5m2": (2, 15)}[format_name]
    magnitude = word & 127
    exponent, fraction = divmod(magnitude, 1 << fraction_bits)
    if (format_name == "e4m3fn" and magnitude == 127) or (
        format_name == "e5m2" and exponent == 31
    ):
        return None
    if exponent == 0:
        value = 0.0 if ftz else math.ldexp(fraction, 1 - bias - fraction_bits)
    else:
        value = math.ldexp((1 << fraction_bits) + fraction, exponent - bias - fraction_bits)
    return -value if word & 128 else value


@lru_cache(maxsize=2)
def exact_codebook(format_name: str) -> Mapping[float, int]:
    result = {}
    for word in range(256):
        value = decode_operand(word, format_name)
        if value is not None:
            result.setdefault(value, word)
    return MappingProxyType(result)


def encode_values(values, shift: int, book: Mapping[float, int]):
    words = bytearray()
    for value in values:
        if type(value) is not int:
            raise ValueError("The declared source consists of integer codes")
        word = book.get(math.ldexp(value, -shift))
        if word is None:
            return None
        words.append(word)
    return bytes(words)


def subnormals_present(words: bytes, format_name: str) -> bool:
    fraction_bits = {"e4m3fn": 3, "e5m2": 2}[format_name]
    return any(0 < (word & 127) < (1 << fraction_bits) for word in words)


@dataclass(frozen=True)
class PreparedFrame:
    """Version-specific RHS state; generating this state costs O(K*N)."""

    format_name: str
    lengths: tuple[int, ...]
    base_bits: int
    ftz: bool
    lhs_shifts: tuple[int, ...]
    rhs_shifts: tuple[int, ...]
    weight_maxima: tuple[int, ...]
    column_l1_maxima: tuple[int, ...]
    rhs_words: bytes | None
    static_refusals: tuple[str, ...]

    @property
    def total_shift(self) -> int:
        return (len(self.lengths) - 1) * self.base_bits


def prepare_weights(weights: Sequence[Sequence[Sequence[int]]], *, format_name: str,
                    base_bits: int, ftz: bool = False) -> PreparedFrame:
    """Prepare one complete native frame; no current activation is inspected."""
    lengths = tuple(len(matrix) for matrix in weights)
    if len(lengths) < 2 or any(length < 1 for length in lengths):
        raise ValueError("At least two nonempty jobs are required")
    if sum(lengths) > NATIVE_K or base_bits < 2:
        raise ValueError("Contraction capacity or radix specification is invalid")
    if any(len(row) != NATIVE_N for matrix in weights for row in matrix):
        raise ValueError("Every weight row must contain all 128 output columns")
    book = exact_codebook(format_name)
    total_shift = (len(lengths) - 1) * base_bits
    lhs_shifts = tuple((total_shift - index * base_bits) // 2 for index in range(len(lengths)))
    rhs_shifts = tuple(total_shift - index * base_bits - lhs_shifts[index]
                       for index in range(len(lengths)))
    maxima, column_sums, segments, refusals = [], [], [], []
    for index, matrix in enumerate(weights):
        maxima.append(max(abs(value) for row in matrix for value in row))
        column_sums.append(max(sum(abs(row[column]) for row in matrix) for column in range(NATIVE_N)))
        segment = encode_values((value for row in matrix for value in row), rhs_shifts[index], book)
        if segment is None:
            refusals.append(f"rhs_unrepresentable:{index}")
        else:
            segments.append(segment)
            if ftz and subnormals_present(segment, format_name):
                refusals.append(f"rhs_flushed:{index}")
    frame = None
    if len(segments) == len(lengths):
        frame = b"".join(segments) + bytes((NATIVE_K - sum(lengths)) * NATIVE_N)
    return PreparedFrame(format_name, lengths, base_bits, ftz, lhs_shifts, rhs_shifts,
                         tuple(maxima), tuple(column_sums), frame, tuple(refusals))


def encode_inputs(inputs: Sequence[Sequence[int]], prepared: PreparedFrame):
    """Scan current codes once for max/L1 and encode; use cached RHS descriptors."""
    if tuple(len(vector) for vector in inputs) != prepared.lengths:
        raise ValueError("Input lengths do not match the prepared layout")
    book = exact_codebook(prepared.format_name)
    source_maxima, source_l1, bounds, segments = [], [], [], []
    refusals = list(prepared.static_refusals)
    for index, vector in enumerate(inputs):
        source_maximum, source_mass = 0, 0
        words, exact, flushed = bytearray(), True, False
        for value in vector:
            if type(value) is not int:
                raise ValueError("The declared source consists of integer codes")
            magnitude = abs(value)
            source_maximum = max(source_maximum, magnitude)
            source_mass += magnitude
            word = book.get(math.ldexp(value, -prepared.lhs_shifts[index]))
            if word is None:
                exact = False
            else:
                words.append(word)
                fraction_bits = {"e4m3fn": 3, "e5m2": 2}[prepared.format_name]
                flushed |= prepared.ftz and 0 < (word & 127) < (1 << fraction_bits)
        source_maxima.append(source_maximum)
        source_l1.append(source_mass)
        bounds.append(min(source_maximum * prepared.column_l1_maxima[index],
                          source_mass * prepared.weight_maxima[index]))
        if not exact:
            refusals.append(f"lhs_unrepresentable:{index}")
        else:
            segments.append(bytes(words))
        if flushed:
            refusals.append(f"lhs_flushed:{index}")
    base = 1 << prepared.base_bits
    mass = sum(bound * (base ** index) for index, bound in enumerate(bounds))
    if 2 * max(bounds) >= base:
        refusals.append("digit_range")
    if mass > FP32_INTEGER_CAPACITY:
        refusals.append("fp32_mass")
    if prepared.total_shift > 126:
        refusals.append("fp32_exponent")
    frame = None
    if len(segments) == len(inputs):
        frame = b"".join(segments) + bytes(NATIVE_K - sum(prepared.lengths))
    return {
        "lhs_words": frame,
        "source_maxima": source_maxima,
        "source_l1": source_l1,
        "bounds": bounds,
        "max_only_bounds": [maximum * column_sum for maximum, column_sum in
                            zip(source_maxima, prepared.column_l1_maxima)],
        "numerator_mass": mass,
        "source_elements_scanned": sum(prepared.lengths),
        "refusals": refusals,
        "admitted": not refusals,
    }


def unpack_integer(integer: int, *, base_bits: int, jobs: int) -> list[int]:
    """Decode a returned exact integer using centered signed radix digits."""
    base, result = 1 << base_bits, []
    for _ in range(jobs - 1):
        digit = ((integer + base // 2) & (base - 1)) - base // 2
        result.append(digit)
        integer = (integer - digit) >> base_bits
    result.append(integer)
    return result
