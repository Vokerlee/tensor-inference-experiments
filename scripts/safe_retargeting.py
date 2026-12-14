"""Exact reference for bounded-error native FP8 storage and later retargeting.

This symbolic model does not implement a native cast, GEMM or timing model.
Original header validity and payload integrity are trusted encoder obligations.
Retargeting receives no original tensor. Output zero signs are not preserved.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from floating_observations import E4, E5, FixedObservation, observe, power

FORMATS = {book.name: book for book in (E4, E5)}


class Refused(ValueError):
    """The declared encoding or target action cannot use this construction."""


@lru_cache(maxsize=512)
def decode(word: int, name: str) -> Fraction:
    if type(word) is not int or not 0 <= word < 256 or name not in FORMATS:
        raise ValueError("a finite supported FP8 word is required")
    mantissa_bits, exponent_bits, bias = (3, 4, 7) if name == E4.name else (2, 5, 15)
    exponent = (word >> mantissa_bits) & ((1 << exponent_bits) - 1)
    mantissa = word & ((1 << mantissa_bits) - 1)
    if (name == E4.name and exponent == 15 and mantissa == 7) or (
            name == E5.name and exponent == 31):
        raise ValueError("nonfinite FP8 words are outside the contract")
    magnitude = (Fraction(mantissa, 1 << mantissa_bits) * power(1 - bias)
                 if not exponent else
                 Fraction((1 << mantissa_bits) + mantissa, 1 << mantissa_bits)
                 * power(exponent - bias))
    return -magnitude if word & 128 else magnitude


@lru_cache(maxsize=2)
def _book(name):
    words = range(255) if name == E4.name else range(252)
    rows = []
    for word in words:
        try:
            rows.append((decode(word, name), word))
        except ValueError:
            continue
    return tuple(rows)


def nearest_word(value: Fraction, name: str, scale: int) -> int:
    normalized = value / power(scale)
    return min(_book(name), key=lambda row: (
        abs(normalized - row[0]), row[1] & 1, row[1]))[1]


@lru_cache(maxsize=2)
def _exact_words(name):
    # Prefer positive zero; zero sign is outside the error contract.
    return {value: word for value, word in reversed(_book(name))}


def admitted(header: FixedObservation, name: str, scale: int) -> bool:
    if name not in FORMATS or type(scale) is not int:
        return False
    book = FORMATS[name]
    return (header.epsilon > 0 and header.required_precision <= book.precision
            and (header.failure is None or scale + book.quantum < header.failure)
            and header.maximum <= book.maximum * power(scale))


def _selection(header):
    if header.epsilon <= 0:
        raise ValueError("a positive fixed tolerance is required")
    if header.maximum <= header.epsilon:
        return E5.name, 0
    for book in (E5, E4):
        scale = header.failure - 1 - book.quantum
        if admitted(header, book.name, scale):
            return book.name, scale
    raise Refused("no covered FP8 action satisfies the source contract")


@dataclass(frozen=True)
class StoredGroup:
    source_id: str
    epoch: int
    header: FixedObservation
    format: str
    scale: int
    payload: bytes


def encode(values, epsilon: Fraction, *, source_id: str, epoch: int = 0,
           storage_menu=None) -> StoredGroup:
    if not source_id or type(epoch) is not int or epoch < 0:
        raise ValueError("a source identity and nonnegative epoch are required")
    values = tuple(values)
    header = observe(values, epsilon)
    name, scale = _selection(header)
    if storage_menu is not None and scale not in storage_menu.get(name, ()):
        raise Refused("the prescribed common coarsest grid is unavailable")
    if header.maximum <= epsilon:
        payload = bytes(len(values))
    else:
        local_codes = {value: nearest_word(value, name, scale) for value in set(values)}
        payload = bytes(local_codes[value] for value in values)
    return StoredGroup(source_id, epoch, header, name, scale, payload)


def retarget(groups, name: str, scale: int, *, epsilon: Fraction,
             expected_bindings) -> tuple[bytes, ...]:
    """Emit independent output buffers using only immutable retained state."""
    groups = tuple(groups)
    if not groups or name not in FORMATS or type(scale) is not int:
        raise Refused("a nonempty supported target query is required")
    if tuple((g.source_id, g.epoch) for g in groups) != tuple(expected_bindings):
        raise Refused("source/version bindings do not match the query")
    words = _exact_words(name)
    bound = FORMATS[name].maximum * power(scale)
    result = []
    for group in groups:
        if group.header.epsilon != epsilon or not admitted(group.header, name, scale):
            raise Refused("the action is not covered and safe for every original group")
        if (group.format, group.scale) != _selection(group.header):
            raise Refused("the retained encoding frame is not the prescribed one")
        output = []
        for word in group.payload:
            value = decode(word, group.format) * power(group.scale)
            value = max(-bound, min(bound, value))
            normalized = value / power(scale)
            if normalized not in words:
                raise Refused("the target grid/precision inclusion does not hold")
            output.append(words[normalized])
        result.append(bytes(output))
    return tuple(result)
