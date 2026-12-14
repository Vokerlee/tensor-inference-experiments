"""Behavioral and state-availability contracts; full oracle audit is separate."""

from fractions import Fraction as F
import inspect
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from safe_retargeting import Refused, decode, encode, retarget

E4, E5 = 'e4m3fn', 'e5m2'


def emit(group, name, scale, epsilon):
    return retarget((group,), name, scale, epsilon=epsilon,
                    expected_bindings=((group.source_id, group.epoch),))[0]


class RetargetingContracts(unittest.TestCase):
    def test_minimum_precision_avoids_the_midpoint_control(self):
        group = encode((F(37, 4), F(1)), F(3, 4), source_id='precision')
        self.assertEqual((group.format, group.scale), (E5, 16))
        self.assertEqual(decode(group.payload[0], E5) * 2**16, F(10))
        output = emit(group, E4, 9, F(3, 4))
        self.assertEqual(decode(output[0], E4) * 2**9, F(10))

    def test_target_range_clipping_consumes_no_new_allowance(self):
        group = encode((F(448),), F(64), source_id='clip')
        output = emit(group, E4, 0, F(64))
        self.assertEqual(output, bytes((126,)))
        self.assertEqual(decode(output[0], E4), F(448))

    def test_same_header_can_retain_different_safe_future_codes(self):
        q = F(1, 512)
        left = encode((F(256), 2*q, 3*q/4), 3*q/4, source_id='left')
        right = encode((F(256), 2*q, 5*q/4), 3*q/4, source_id='right')
        self.assertEqual(left.header, right.header)
        self.assertEqual(emit(left, E4, 1, 3*q/4)[2], 0)
        self.assertEqual(emit(right, E4, 1, 3*q/4)[2], 1)

    def test_original_state_is_immutable_and_query_bindings_are_required(self):
        group = encode((F(448),), F(64), source_id='versioned', epoch=7)
        before = (group.payload, group.scale, group.header)
        emit(group, E4, 0, F(64))
        emit(group, E5, group.scale, F(64))
        self.assertEqual(before, (group.payload, group.scale, group.header))
        with self.assertRaises(Refused):
            retarget((group,), E4, 0, epsilon=F(64), expected_bindings=(('versioned', 8),))
        with self.assertRaises(Refused):
            emit(group, E4, 0, F(65))
        self.assertEqual(tuple(inspect.signature(retarget).parameters),
                         ('groups', 'name', 'scale', 'epsilon', 'expected_bindings'))

    def test_unavailable_coarsest_grid_is_not_silently_substituted(self):
        with self.assertRaises(Refused):
            encode((F(1), F(5, 8)), F(1, 2), source_id='menu',
                   storage_menu={E5: (15,), E4: (9,)})

    def test_refusal_does_not_invent_an_encoded_fallback(self):
        with self.assertRaises(Refused):
            encode((F(1), F(17, 16)), F(1, 2**26), source_id='refuse')

    def test_zero_and_subnormal_sources_use_the_declared_error_contract(self):
        zero = encode((F(0), F(0)), F(1, 16), source_id='zero')
        self.assertEqual(emit(zero, E4, -150, F(1, 16)), bytes(2))
        unit = F(1, 2**133)
        small = encode((3*unit,), unit, source_id='subnormal')
        output = emit(small, E4, -140, unit)
        self.assertEqual(output, bytes((126,)))
        self.assertEqual(decode(output[0], E4) * F(1, 2**140), F(7, 2)*unit)

    def test_encoder_does_not_keep_source_valued_global_cache_keys(self):
        from safe_retargeting import nearest_word
        self.assertFalse(hasattr(nearest_word, 'cache_info'))
        with self.assertRaises(ValueError):
            encode((1.0,), F(1, 16), source_id='inexact')
        with self.assertRaises(ValueError):
            encode((F(1),), F(0), source_id='zero-budget')


if __name__ == '__main__':
    unittest.main()
