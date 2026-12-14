"""Behavioral contracts; full finite numerical coverage is independently audited."""

from fractions import Fraction as F
import inspect
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from safe_retargeting import Refused, encode as old_encode
from scalar_witnesses import encode, observe_view, retarget_view, scalar

E4, E5 = 'e4m3fn', 'e5m2'


def emit(groups, coordinates, fmt=E5, scale=0):
    return retarget_view(groups, coordinates, fmt, scale, epsilon=groups[0].header.epsilon,
        expected_bindings=tuple((g.source_id, g.epoch) for g in groups))


class ScalarWitnessContracts(unittest.TestCase):
    def test_candidate_operates_with_all_old_search_loops_blocked(self):
        blocked = AssertionError('old search called')
        with patch('floating_observations.observe', side_effect=blocked), \
             patch('safe_retargeting.observe', side_effect=blocked), \
             patch('floating_observations._failure', side_effect=blocked), \
             patch('floating_observations.precision_error', side_effect=blocked):
            item = scalar(0x3f89, F(3, 32))
            self.assertEqual((item.value, item.precision, item.failure), (F(1), 1, 1))
            group = encode((0x3f90, 0x3f89), F(3, 32), source_id='blocked')
            self.assertEqual(group.payload, bytes((9, 8)))

    def test_included_lower_boundary_uses_lower_minus_one(self):
        item = scalar(0x40a0, F(1))  # Five, interval [4, 6].
        self.assertEqual((item.value, item.precision, item.failure), (F(4), 1, 3))
        self.assertEqual(item.trace[3:5], (4, 6))

    def test_new_bytes_preserve_a_view_lost_by_parent_nearest_rounding(self):
        epsilon = F(3, 32)
        left = encode((0x3f90, 0x3f89), epsilon, source_id='same')
        right = encode((0x3f90, 0x3f90), epsilon, source_id='same')
        old_left = old_encode((F(9, 8), F(137, 128)), epsilon, source_id='same')
        old_right = old_encode((F(9, 8), F(9, 8)), epsilon, source_id='same')
        self.assertEqual(old_left, old_right)
        self.assertEqual(left.header, right.header)
        self.assertEqual(emit((left,), ((0, 1),)), bytes((60,)))
        for group in (right, old_left):
            with self.assertRaises(Refused):
                emit((group,), ((0, 1),))

    def test_gather_duplicates_preserve_order_bindings_and_immutable_state(self):
        epsilon = F(3, 32)
        left = encode((0x3f90, 0x3f89), epsilon, source_id='left', epoch=3)
        right = encode((0xbf90, 0xbf89), epsilon, source_id='right', epoch=3)
        before = (left.payload, right.payload, left.header, right.header)
        self.assertEqual(emit((left, right), ((0, 1), (1, 1), (0, 1))), bytes((60, 188, 60)))
        self.assertEqual(before, (left.payload, right.payload, left.header, right.header))
        with self.assertRaises(Refused):
            retarget_view((left,), ((0, 1),), E5, 0, epsilon=epsilon,
                          expected_bindings=(('left', 4),))
        with self.assertRaises(Refused):
            emit((left,), ((0, -1),))

    def test_identical_range_states_do_not_invent_complete_finite_admission(self):
        unit = F(2)**-133
        left = encode((8, 3), unit, source_id='range')
        right = encode((8, 5), unit, source_id='range')
        self.assertEqual(left, right)
        self.assertEqual(left.payload, bytes((2, 1)))
        for group in (left, right):
            with self.assertRaises(Refused):
                emit((group,), ((0, 1),), E4, -140)

    def test_subnormal_and_extreme_witnesses_remain_exact_symbolic_values(self):
        unit = F(2)**-133
        item = scalar(3, unit)
        self.assertEqual((item.value, item.precision, item.failure), (4*unit, 1, -130))
        extreme = scalar(0x7f7f, F(2)**126)
        self.assertEqual((extreme.value, extreme.precision, extreme.failure), (F(2)**128, 1, 129))
        group = encode((0x7f7f, 0xff7f), F(2)**126, source_id='extreme')
        self.assertEqual(group.payload, bytes((1, 129)))

    def test_source_tolerance_and_initial_refusal_are_explicit(self):
        for raw in (0x7f80, 0x7fc0, 1.0, -1):
            with self.assertRaises(ValueError):
                scalar(raw, F(1, 16))
        for epsilon in (F(0), F(-1), 0.1):
            with self.assertRaises(ValueError):
                scalar(0x3f80, epsilon)
        with self.assertRaises(Refused):
            encode((0x3f80, 0x3f88), F(2)**-26, source_id='refuse')

    def test_zero_ray_and_source_free_view_signature(self):
        epsilon = F(2)**-24
        for words in ((0, 0x8000), (0x3300, 0xb300)):
            group = encode(words, epsilon, source_id='ray')
            self.assertEqual(group.payload, bytes(2))
            header, _ = observe_view((group,), ((0, 0), (0, 1)), epsilon=epsilon,
                                     expected_bindings=(('ray', 0),))
            self.assertEqual((header.required_precision, header.failure), (1, None))
            with self.assertRaises(Refused):
                retarget_view((group,), ((0, 0),), E5, 0, epsilon=epsilon*2,
                              expected_bindings=(('ray', 0),))
        self.assertEqual(tuple(inspect.signature(retarget_view).parameters),
            ('groups', 'coordinates', 'name', 'scale', 'epsilon', 'expected_bindings'))


if __name__ == '__main__':
    unittest.main()
