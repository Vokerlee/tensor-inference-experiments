"""State and boundary contracts; numerical evidence has a separate old oracle."""

from dataclasses import replace
from fractions import Fraction as F
import inspect
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from bf16_cache_expansion import bf16_word, expand
from safe_retargeting import Refused, decode, encode


def output(group):
    return expand((group,), epsilon=group.header.epsilon,
                  expected_bindings=((group.source_id, group.epoch),))[0]


class ExpansionContracts(unittest.TestCase):
    def test_api_receives_no_source_and_preserves_original_carrier(self):
        group = encode((F(37, 4), F(1)), F(3, 4), source_id='immutable', epoch=3)
        before = (group.payload, group.header, group.format, group.scale)
        self.assertEqual(tuple(inspect.signature(expand).parameters),
                         ('groups', 'epsilon', 'expected_bindings'))
        self.assertEqual(output(group), struct.pack('<2H', 0x4120, 0x3f80))
        self.assertEqual(before, (group.payload, group.header, group.format, group.scale))
        self.assertEqual(output(group), output(group))

    def test_source_version_and_original_allowance_must_match(self):
        group = encode((F(1),), F(1, 16), source_id='binding', epoch=3)
        with self.assertRaises(Refused):
            expand((group,), epsilon=F(1, 16), expected_bindings=(('binding', 4),))
        with self.assertRaises(Refused):
            expand((group,), epsilon=F(1, 8), expected_bindings=(('binding', 3),))

    def test_wrong_frame_is_not_a_valid_original_carrier(self):
        group = encode((F(1),), F(1, 16), source_id='frame')
        with self.assertRaises(Refused):
            output(replace(group, scale=group.scale+1))
        with self.assertRaises(Refused):
            expand((), epsilon=F(1, 16), expected_bindings=())

    def test_extreme_carrier_is_clipped_before_finite_bf16_conversion(self):
        maximum = 255 * F(2)**120
        group = encode((maximum, -maximum), F(2)**126, source_id='extreme')
        physical = decode(group.payload[0], group.format) * F(2)**group.scale
        self.assertEqual(physical, F(2)**128)
        self.assertEqual(output(group), struct.pack('<2H', 0x7f7f, 0xff7f))

    def test_signed_subnormals_zero_and_ray_are_not_flushed(self):
        unit = F(2)**-133
        group = encode((3*unit, -3*unit), unit, source_id='subnormal')
        self.assertEqual(output(group), struct.pack('<2H', 4, 0x8004))
        for values in ((F(0), F(0)), (F(2)**-25, -F(2)**-25)):
            group = encode(values, F(2)**-24, source_id='ray')
            self.assertEqual(output(group), bytes(4))
        self.assertEqual(bf16_word(unit), 1)
        self.assertEqual(bf16_word(127*unit), 127)
        self.assertEqual(bf16_word(128*unit), 128)

    def test_later_clipped_output_is_not_silently_rounded_to_bf16(self):
        with self.assertRaises(ValueError):
            bf16_word(F(7, 2) * F(2)**-133)
        with self.assertRaises(ValueError):
            bf16_word(F(2)**128)


if __name__ == '__main__':
    unittest.main()
