"""Exact scalar witnesses and source-free copied views of native FP8 bytes.

The integer selector recovers tolerance-qualified precision/grid fields without
search loops. Original parent range bounds remain a separate conservative
guard. These operand guarantees do not establish device arithmetic or quality.
"""

from dataclasses import dataclass
from fractions import Fraction

from floating_observations import FixedObservation, power
from safe_retargeting import (
    FORMATS, Refused, StoredGroup, _exact_words, _selection, decode,
)


@dataclass(frozen=True)
class ScalarWitness:
    value: Fraction
    precision: int
    failure: int | None
    # Acquisition trace only; encode() does not retain these per-value fields.
    trace: tuple


def _normalized(word):
    if type(word) is not int or not 0 <= word < 65536:
        raise ValueError("a raw finite BF16 word is required")
    exponent, fraction = (word >> 7) & 255, word & 127
    if exponent == 255:
        raise ValueError("nonfinite BF16 is outside the source contract")
    mantissa = fraction if not exponent else 128 + fraction
    exponent = -133 if not exponent else exponent - 134
    if mantissa:
        trailing = (mantissa & -mantissa).bit_length() - 1
        mantissa >>= trailing
        exponent += trailing
    return (-1 if word & 0x8000 else 1), mantissa, exponent


def _witness(sign, mantissa, exponent, epsilon):
    magnitude = mantissa * power(exponent)
    if magnitude <= epsilon:
        return ScalarWitness(Fraction(0), 1, None,
                             (mantissa, exponent, None, None, None, None, None, None))
    allowance = epsilon // power(exponent)
    lower, upper = mantissa - allowance, mantissa + allowance
    difference = (lower - 1) ^ upper
    shift = difference.bit_length() - 1
    coefficient = upper >> shift
    return ScalarWitness(sign * coefficient * power(exponent + shift),
                         coefficient.bit_length(), exponent + shift + 1,
                         (mantissa, exponent, allowance, lower, upper,
                          difference, shift, coefficient))


def scalar(word: int, epsilon: Fraction) -> ScalarWitness:
    """Acquire one witness from a raw BF16 word and an exact positive budget."""
    if not isinstance(epsilon, Fraction) or epsilon <= 0:
        raise ValueError("an exact positive tolerance is required")
    return _witness(*_normalized(word), epsilon)


def encode(words, epsilon: Fraction, *, source_id: str, epoch: int = 0) -> StoredGroup:
    """Retain bytes/header/frame only; scalar traces and sources are released."""
    if not isinstance(epsilon, Fraction) or epsilon <= 0:
        raise ValueError("an exact positive tolerance is required")
    if not source_id or type(epoch) is not int or epoch < 0:
        raise ValueError("a source identity and nonnegative epoch are required")
    words = tuple(words)
    if not words:
        raise ValueError("a nonempty source group is required")
    maximum, precision, failures, witnesses = Fraction(0), 1, [], []
    for word in words:
        sign, mantissa, exponent = _normalized(word)
        maximum = max(maximum, mantissa * power(exponent))
        witness = _witness(sign, mantissa, exponent, epsilon)
        precision = max(precision, witness.precision)
        if witness.failure is not None:
            failures.append(witness.failure)
        witnesses.append(witness.value)
    header = FixedObservation(epsilon, maximum, min(failures, default=None), precision)
    name, scale = _selection(header)
    table, step = _exact_words(name), power(scale)
    output = []
    for value in witnesses:
        normalized = value / step
        if normalized not in table:
            raise Refused("a scalar witness does not fit the prescribed parent frame")
        output.append(table[normalized])
    return StoredGroup(source_id, epoch, header, name, scale, bytes(output))


def _structure(value):
    if not value:
        return 1, None
    numerator = abs(value.numerator)
    trailing = (numerator & -numerator).bit_length() - 1
    precision = (numerator >> trailing).bit_length()
    exponent = trailing - (value.denominator.bit_length() - 1)
    return precision, exponent + 1


def observe_view(groups, coordinates, *, epsilon: Fraction, expected_bindings):
    """Recover selected-byte structure, using original parent maxima for range.

    Precision/grid fields equal original-source fields for valid new witnesses.
    Other source-close encodings give a sound, potentially incomplete control.
    Coordinates preserve order and duplicates; no original tensor is accepted.
    """
    groups, coordinates = tuple(groups), tuple(coordinates)
    if not groups or not coordinates:
        raise Refused("nonempty retained parents and a copied view are required")
    if tuple((g.source_id, g.epoch) for g in groups) != tuple(expected_bindings):
        raise Refused("source/version bindings do not match the query")
    for group in groups:
        if group.header.epsilon != epsilon or (group.format, group.scale) != _selection(group.header):
            raise Refused("the original tolerance and encoding frame are required")
    maximum, precision, failures, values = Fraction(0), 1, [], []
    for parent, index in coordinates:
        if (type(parent) is not int or type(index) is not int or
                not 0 <= parent < len(groups) or not 0 <= index < len(groups[parent].payload)):
            raise Refused("a coordinate is outside its retained parent")
        group = groups[parent]
        maximum = max(maximum, group.header.maximum)
        value = decode(group.payload[index], group.format) * power(group.scale)
        local_precision, failure = _structure(value)
        precision = max(precision, local_precision)
        if failure is not None:
            failures.append(failure)
        values.append(value)
    return FixedObservation(epsilon, maximum, min(failures, default=None), precision), tuple(values)


def retarget_view(groups, coordinates, name: str, scale: int, *, epsilon: Fraction,
                  expected_bindings) -> bytes:
    """Convert a copied view under the explicit original-parent range guard."""
    header, values = observe_view(groups, coordinates, epsilon=epsilon,
                                  expected_bindings=expected_bindings)
    if name not in FORMATS or type(scale) is not int:
        raise Refused("a supported target format and integer scale are required")
    table, step = _exact_words(name), power(scale)
    bound = FORMATS[name].maximum * step
    if header.maximum > bound:
        raise Refused("the target range does not cover every referenced parent")
    output = []
    for value in values:
        normalized = max(-bound, min(bound, value)) / step
        if normalized not in table:
            raise Refused("exact target membership does not hold")
        output.append(table[normalized])
    return bytes(output)
