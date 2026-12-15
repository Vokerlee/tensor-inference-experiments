"""Exact reference for retaining a finite current-range quantization menu.

This is a decoded-real scalar-code contract. It does not specify native
scale arithmetic, matrix execution, network quality or hardware cost.
"""

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable


WIDTHS = tuple(range(2, 9))
FORMAT = "current-range-menu-v1"


def binary_power(exponent: int) -> Fraction:
    return (Fraction(1 << exponent) if exponent >= 0
            else Fraction(1, 1 << -exponent))


def bf16_value(word: int) -> Fraction:
    if type(word) is not int or not 0 <= word < 65536:
        raise ValueError("a BF16 word is required")
    exponent, trailing = (word >> 7) & 255, word & 127
    if exponent == 255:
        raise ValueError("nonfinite BF16 word")
    value = (trailing * binary_power(-133) if not exponent
             else (128 + trailing) * binary_power(exponent - 134))
    return -value if word & 32768 else value


def nearest_integer(value: Fraction) -> int:
    lower, remainder = divmod(value.numerator, value.denominator)
    above_half = 2 * remainder > value.denominator
    even_tie = 2 * remainder == value.denominator and lower % 2 != 0
    return lower + int(above_half or even_tie)


def direct_code(source: Fraction, maximum: Fraction, width: int) -> int:
    if width not in WIDTHS or maximum <= 0 or abs(source) > maximum:
        raise ValueError("positive maximum, covered source and width 2..8 required")
    return nearest_integer(((1 << (width - 1)) - 1) * source / maximum)


def _fraction_pair(value: Fraction) -> list[int]:
    return [value.numerator, value.denominator]


@dataclass(frozen=True)
class Region:
    lower: Fraction
    upper: Fraction
    lower_closed: bool
    upper_closed: bool
    codes: tuple[int, ...]

    def as_dict(self) -> dict:
        return {
            "lower": _fraction_pair(self.lower),
            "upper": _fraction_pair(self.upper),
            "lower_closed": self.lower_closed,
            "upper_closed": self.upper_closed,
            "kind": "singleton" if self.lower == self.upper else "interval",
            "codes": list(self.codes),
        }


@dataclass(frozen=True)
class Encoding:
    class_id: int
    master_code: int
    local_rank: int
    boundary_comparisons: int
    relation_tests: int


@dataclass(frozen=True)
class Carrier:
    regions: tuple[Region, ...]
    fibres: dict[int, tuple[int, ...]]

    def encode(self, source: Fraction, maximum: Fraction) -> Encoding:
        # Master encoding is paid separately from the additional comparisons.
        master = direct_code(source, maximum, 8)
        normalized = source / maximum
        choices = self.fibres[master]
        left, right, comparisons, relation_tests = 0, len(choices) - 1, 0, 0
        while left < right:
            middle = (left + right) // 2
            region = self.regions[choices[middle]]
            comparisons += 1
            less = normalized < region.upper
            relation_tests += 1
            at_closed_endpoint = False
            if not less:
                at_closed_endpoint = normalized == region.upper and region.upper_closed
                relation_tests += 1
            if less or at_closed_endpoint:
                right = middle
            else:
                left = middle + 1
        return Encoding(choices[left], master, left, comparisons, relation_tests)

    def decode(self, class_id: int, width: int) -> int:
        if type(class_id) is not int or not 0 <= class_id < len(self.regions):
            raise ValueError("invalid retained class ID")
        if width not in WIDTHS:
            raise ValueError("unsupported late width query")
        return self.regions[class_id].codes[width - 2]

    def decode_embedded(self, master_code: int, local_rank: int, width: int) -> int:
        if type(master_code) is not int or master_code not in self.fibres:
            raise ValueError("invalid retained master code")
        choices = self.fibres[master_code]
        if type(local_rank) is not int or not 0 <= local_rank < len(choices):
            raise ValueError("invalid continuation rank")
        return self.decode(choices[local_rank], width)

    def as_dict(self) -> dict:
        return {
            "format": FORMAT,
            "widths": list(WIDTHS),
            "semantics": "integer RNE(q_b*x/A), exact real normalization",
            "regions": [region.as_dict() for region in self.regions],
            "fibres": {str(code): list(ids) for code, ids in sorted(self.fibres.items())},
        }


def build_carrier() -> Carrier:
    boundaries = sorted({
        Fraction(2 * index + 1, 2 * bound)
        for width in WIDTHS
        for bound in [(1 << (width - 1)) - 1]
        for index in range(-bound, bound)
    })
    endpoints = [Fraction(-1), *boundaries, Fraction(1)]

    def labels(value: Fraction) -> tuple[int, ...]:
        return tuple(direct_code(value, Fraction(1), width) for width in WIDTHS)

    cells = [
        {"lower": left, "upper": right, "lower_closed": index == 0,
         "upper_closed": index == len(endpoints) - 2,
         "codes": labels((left + right) / 2)}
        for index, (left, right) in enumerate(zip(endpoints, endpoints[1:]))
    ]
    singleton_after = {}
    for index, boundary in enumerate(boundaries):
        code = labels(boundary)
        if code == cells[index]["codes"]:
            cells[index]["upper_closed"] = True
        elif code == cells[index + 1]["codes"]:
            cells[index + 1]["lower_closed"] = True
        else:
            singleton_after[index] = Region(boundary, boundary, True, True, code)
    regions = []
    for index, cell in enumerate(cells):
        regions.append(Region(**cell))
        if index in singleton_after:
            regions.append(singleton_after[index])
    fibres = {}
    for class_id, region in enumerate(regions):
        fibres.setdefault(region.codes[-1], []).append(class_id)
    return Carrier(tuple(regions), {code: tuple(ids) for code, ids in fibres.items()})


def carrier_from_dict(value: dict) -> Carrier:
    if value.get("format") != FORMAT or value.get("widths") != list(WIDTHS):
        raise ValueError("unknown carrier descriptor")
    regions = tuple(
        Region(Fraction(*item["lower"]), Fraction(*item["upper"]),
               item["lower_closed"], item["upper_closed"], tuple(item["codes"]))
        for item in value["regions"]
    )
    fibres = {int(code): tuple(ids) for code, ids in value["fibres"].items()}
    return Carrier(regions, fibres)


def pack_bits(values: Iterable[int], width: int) -> bytes:
    if type(width) is not int or not 1 <= width <= 16:
        raise ValueError("packed width must be between 1 and 16")
    output = bytearray()
    buffer, available = 0, 0
    for value in values:
        if type(value) is not int or not 0 <= value < 1 << width:
            raise ValueError("value does not fit retained field")
        buffer |= value << available
        available += width
        while available >= 8:
            output.append(buffer & 255)
            buffer >>= 8
            available -= 8
    if available:
        output.append(buffer)
    return bytes(output)


def unpack_bits(payload: bytes, width: int, count: int) -> tuple[int, ...]:
    if (type(width) is not int or not 1 <= width <= 16
            or type(count) is not int or count < 0):
        raise ValueError("invalid retained payload dimensions")
    if len(payload) != (width * count + 7) // 8:
        raise ValueError("retained payload length mismatch")
    used = width * count % 8
    if used and payload[-1] >> used:
        raise ValueError("nonzero retained payload padding")
    values = []
    for index in range(count):
        offset, shift = divmod(index * width, 8)
        word = int.from_bytes(payload[offset:offset + 3], "little")
        values.append((word >> shift) & ((1 << width) - 1))
    return tuple(values)
