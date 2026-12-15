"""Exact reference state for late source-SSE budgets and fresh width queries.

This specifies decoded-real BF16 quantization, not native scale arithmetic,
receiver quality, target timing or a cheap hardware implementation.
"""

from dataclasses import dataclass
from fractions import Fraction as F
import struct

from range_menu_carrier import (
    WIDTHS, bf16_value, binary_power, build_carrier, nearest_integer,
    pack_bits, unpack_bits,
)


FORMAT = "late-budget-precision-v1"
SLOTS = 495


def bf16_from_fp32(word: int) -> int:
    if type(word) is not int or not 0 <= word < 1 << 32:
        raise ValueError("a binary32 input word is required")
    if word & 0x7F800000 == 0x7F800000:
        raise ValueError("nonfinite input")
    rounded = (word + 0x7FFF + ((word >> 16) & 1)) >> 16
    if rounded & 0x7F80 == 0x7F80:
        raise ValueError("BF16 preparation overflow")
    return rounded


def maximum_parts(word: int) -> tuple[int, int]:
    if type(word) is not int or not 0 < word < 0x7F80:
        raise ValueError("positive finite BF16 maximum required")
    field, trailing = word >> 7, word & 127
    if field:
        return field - 127, 128 + trailing
    significant = trailing.bit_length()
    return significant - 1 - 133, trailing << (8 - significant)


def field_widths(count: int, maximum: int) -> tuple[int, ...]:
    if type(count) is not int or not 1 <= count <= 256:
        raise ValueError("count must be between one and 256")
    exponent, _ = maximum_parts(maximum)
    bits = (count - 1).bit_length()
    tail = 0 if exponent <= -125 else max(0, 2 * exponent + 250 + bits)
    return (16, *((bits + 30,) * 7), bits + 32, tail)


def pack_fields(values, widths) -> bytes:
    if len(values) != len(widths):
        raise ValueError("metadata field count differs")
    packed, offset = 0, 0
    for value, width in zip(values, widths):
        if (type(value) is not int or type(width) is not int or width < 0
                or not 0 <= value < 1 << width):
            raise ValueError("metadata field does not fit")
        packed |= value << offset
        offset += width
    return packed.to_bytes((offset + 7) // 8, "little")


def unpack_fields(payload: bytes, widths) -> tuple[int, ...]:
    total = sum(widths)
    if len(payload) != (total + 7) // 8:
        raise ValueError("metadata length differs")
    packed = int.from_bytes(payload, "little")
    if packed >> total:
        raise ValueError("nonzero metadata padding")
    values, offset = [], 0
    for width in widths:
        values.append((packed >> offset) & ((1 << width) - 1))
        offset += width
    return tuple(values)


@dataclass(frozen=True)
class MenuTable:
    rows: tuple[tuple[int, ...] | None, ...]

    def codes(self, identity: int) -> tuple[int, ...]:
        if type(identity) is not int or not 0 <= identity < SLOTS:
            raise ValueError("invalid sum-code ID")
        row = self.rows[identity]
        if row is None:
            raise ValueError("unrealizable sum-code ID")
        return row

    def payload(self) -> bytes:
        return b"".join(struct.pack("<B7b", 0, *([0] * 7)) if row is None
                        else struct.pack("<B7b", 1, *row) for row in self.rows)


def prepare_table() -> MenuTable:
    rows = [None] * SLOTS
    for region in build_carrier().regions:
        identity = 247 + sum(region.codes)
        if rows[identity] is not None and rows[identity] != region.codes:
            raise ValueError("rank sum failed to distinguish joint codes")
        rows[identity] = region.codes
    return MenuTable(tuple(rows))


@dataclass(frozen=True)
class Retained:
    count: int
    payload: bytes
    metadata: bytes
    work: dict[str, int]


@dataclass(frozen=True)
class Answers:
    maximum: int
    codes: tuple[tuple[int, ...], ...]
    errors: tuple[F, ...]
    energy: F
    bulk_counters: tuple[int, ...]
    source_counter: int
    tail_counter: int


def encode(words: tuple[int, ...]) -> Retained:
    if not 1 <= len(words) <= 256:
        raise ValueError("one through 256 BF16 source words required")
    if any(type(word) is not int or not 0 <= word < 65536
           or word & 0x7F80 == 0x7F80 for word in words):
        raise ValueError("finite BF16 source words required")
    maximum = max(word & 32767 for word in words)
    work = dict(source_values=len(words), input_word_validation_values=len(words),
                source_decodes=0, tail_membership_tests=0, bulk_grid_queries=0,
                bulk_numerator_shifts=0, bulk_numerator_subtractions=0,
                bulk_peak_shifts=0, maximum_magnitude_queries=len(words),
                maximum_source_read_bytes=2 * len(words),
                post_maximum_source_read_bytes=2 * len(words),
                transient_raw_group_bytes=2 * len(words), bulk_values=0,
                tail_values=0, code_evaluations=0, sum_id_additions=0,
                bulk_residual_products=0, bulk_residual_squares=0,
                bulk_counter_additions=0, bulk_source_squares=0,
                bulk_source_additions=0, tail_squares=0,
                tail_alignments=0, tail_counter_additions=0)
    if maximum == 0:
        work["post_maximum_source_read_bytes"] = 0
        return Retained(len(words), b"", b"\0\0", work)
    exponent, mantissa = maximum_parts(maximum)
    threshold, unit = binary_power(exponent - 8), binary_power(exponent - 15)
    peak = 256 * mantissa
    counters, source_sum, tail_sum, identities = [0] * 7, 0, 0, []
    for word in words:
        value = bf16_value(word)
        work["source_decodes"] += 1
        work["tail_membership_tests"] += 1
        if abs(value) < threshold:
            identities.append(247)
            field, trailing = (word >> 7) & 255, word & 127
            significand = trailing if not field else 128 + trailing
            power = -133 if not field else field - 134
            tail_sum += significand * significand << (2 * power + 266)
            work["tail_values"] += 1
            work["tail_squares"] += 1
            work["tail_alignments"] += 1
            work["tail_counter_additions"] += 1
            continue
        scaled = value / unit
        work["bulk_grid_queries"] += 1
        if scaled.denominator != 1:
            raise ValueError("bulk source does not lie on the declared grid")
        integer = scaled.numerator
        codes = []
        for index, width in enumerate(WIDTHS):
            bound = (1 << (width - 1)) - 1
            numerator = (integer << (width - 1)) - integer
            code = nearest_integer(F(numerator, peak))
            codes.append(code)
            residual = numerator - ((mantissa * code) << 8)
            counters[index] += residual * residual
        identities.append(codes[0] + codes[1] + codes[2] + codes[3]
                          + codes[4] + codes[5] + codes[6] + 247)
        source_sum += integer * integer
        work["bulk_values"] += 1
        work["code_evaluations"] += 7
        work["sum_id_additions"] += 7
        work["bulk_numerator_shifts"] += 7
        work["bulk_numerator_subtractions"] += 7
        work["bulk_peak_shifts"] += 7
        work["bulk_residual_products"] += 7
        work["bulk_residual_squares"] += 7
        work["bulk_counter_additions"] += 7
        work["bulk_source_squares"] += 1
        work["bulk_source_additions"] += 1
    metadata = pack_fields((maximum, *counters, source_sum, tail_sum),
                           field_widths(len(words), maximum))
    return Retained(len(words), pack_bits(identities, 9), metadata, work)


def query(payload: bytes, metadata: bytes, count: int, table: MenuTable) -> Answers:
    if type(count) is not int or not 1 <= count <= 256 or len(metadata) < 2:
        raise ValueError("invalid retained dimensions")
    maximum = int.from_bytes(metadata[:2], "little")
    if maximum == 0:
        if metadata != b"\0\0" or payload:
            raise ValueError("malformed zero bypass")
        return Answers(0, ((0,) * 7,) * count, (F(0),) * 7, F(0),
                       (0,) * 7, 0, 0)
    fields = unpack_fields(metadata, field_widths(count, maximum))
    counters, source_sum, tail_sum = fields[1:8], fields[8], fields[9]
    exponent, _ = maximum_parts(maximum)
    codes = tuple(table.codes(i) for i in unpack_bits(payload, 9, count))
    tail = binary_power(-266) * tail_sum
    factor = binary_power(2 * exponent - 30)
    errors = tuple(factor * counter / (((1 << (b - 1)) - 1) ** 2) + tail
                   for b, counter in zip(WIDTHS, counters))
    energy = factor * source_sum + tail
    return Answers(maximum, codes, errors, energy, counters, source_sum, tail_sum)


def plans(first: Answers, second: Answers) -> tuple[dict, ...]:
    return tuple(dict(widths=(a, b), cost=len(first.codes) * a + len(second.codes) * b,
                      error=first.errors[a - 2] + second.errors[b - 2])
                 for a in WIDTHS for b in WIDTHS)


def select(choices: tuple[dict, ...], budget: F) -> dict | None:
    if budget < 0:
        raise ValueError("nonnegative error budget required")
    admitted = [row for row in choices if row["error"] <= budget]
    return min(admitted, key=lambda row: (row["cost"], *row["widths"])) if admitted else None


def budget_points(choices: tuple[dict, ...]) -> tuple[F, ...]:
    boundaries = sorted({F(0), *(row["error"] for row in choices)})
    points = set(boundaries)
    points.update((a + b) / 2 for a, b in zip(boundaries, boundaries[1:]))
    points.add(boundaries[-1] + 1)
    return tuple(sorted(points))
