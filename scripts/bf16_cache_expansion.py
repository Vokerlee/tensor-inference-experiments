"""Expand original coarsest-safe FP8 carriers to bounded-error BF16 words.

This exact reference preserves an operand error contract, not original bits or
device arithmetic. Valid original encoder state is trusted. No source tensor
is accepted by the expansion API. Output zero signs are not preserved.
"""

from fractions import Fraction
import struct

from floating_observations import power, require_source
from safe_retargeting import Refused, StoredGroup, _selection, decode

BF16_MAXIMUM = 255 * power(120)
BF16_UNIT = power(-133)


def bf16_word(value: Fraction) -> int:
    """Encode an exactly representable finite value; never silently round it."""
    require_source(value)
    if not value:
        return 0
    sign = 0x8000 if value < 0 else 0
    magnitude = abs(value)
    if magnitude < power(-126):
        return sign | int(magnitude / BF16_UNIT)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    exponent -= magnitude < power(exponent)
    significand = int(magnitude / power(exponent - 7))
    return sign | ((exponent + 127) << 7) | (significand - 128)


def expand(groups, *, epsilon: Fraction, expected_bindings) -> tuple[bytes, ...]:
    """Return little-endian BF16 buffers using only immutable retained state.

    Expand the original carrier, not a later range-clipped FP8 output. Clipping
    to the finite BF16 interval preserves error because it contains the source.
    Initial FP8 refusal needs a separately retained original raw BF16 buffer.
    """
    groups = tuple(groups)
    if not groups or any(not isinstance(group, StoredGroup) for group in groups):
        raise Refused("nonempty original stored groups are required")
    if tuple((g.source_id, g.epoch) for g in groups) != tuple(expected_bindings):
        raise Refused("source/version bindings do not match the query")
    result = []
    for group in groups:
        if epsilon <= 0 or group.header.epsilon != epsilon:
            raise Refused("the original positive tolerance must match")
        if (group.format, group.scale) != _selection(group.header):
            raise Refused("the original coarsest-safe encoding frame is required")
        if group.header.maximum <= epsilon and any(group.payload):
            raise Refused("the zero/RAY carrier must contain canonical zero bytes")
        output = []
        for word in group.payload:
            value = decode(word, group.format) * power(group.scale)
            clipped = max(-BF16_MAXIMUM, min(BF16_MAXIMUM, value))
            try:
                output.append(bf16_word(clipped))
            except ValueError as error:
                raise Refused("the carrier is not exactly representable as BF16") from error
        result.append(struct.pack('<' + 'H' * len(output), *output))
    return tuple(result)
