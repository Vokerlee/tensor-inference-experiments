"""Source-free interface, sparse-side reads and finite-boundary contracts."""

from dataclasses import fields, replace
from fractions import Fraction as F
import inspect
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from finite_native_cache import (
    FiniteCache, FiniteRefused, anchor, exact_prepare, exact_query, point, prepare,
    query, recover, value,
)
from safe_retargeting import Refused
from scalar_witnesses import encode

E4, E5 = 'e4m3fn', 'e5m2'


def retained(words, epsilon=F(3, 32)):
    return prepare(encode(words, epsilon, source_id='same', epoch=3), words)


def emit(cache, coordinates, name=E5, scale=-16):
    return query((cache,), coordinates, name, scale, epsilon=cache.epsilon,
                 expected_bindings=((cache.source_id, cache.epoch),))


class FiniteCacheContracts(unittest.TestCase):
    def test_minimal_state_and_source_free_query(self):
        ws = (0x3f90, 0x3f89)
        group = encode(ws, F(3, 32), source_id='same', epoch=3)
        left = prepare(group, ws)
        changed_header = replace(group.header, maximum=F(999))
        self.assertEqual(left, prepare(replace(group, header=changed_header), ws))
        self.assertEqual(tuple(f.name for f in fields(FiniteCache)),
                         ('source_id', 'epoch', 'epsilon', 'format', 'scale', 'payload', 'exceptions'))
        self.assertEqual(tuple(inspect.signature(query).parameters),
                         ('groups', 'coordinates', 'name', 'scale', 'epsilon', 'expected_bindings'))
        with patch('finite_native_cache.source_value', side_effect=AssertionError('source access')):
            own = emit(left, ((0, 0), (0, 1)), left.format, left.scale)
        self.assertEqual(own.payload, left.payload)
        self.assertEqual(own.exception_reads, 0)

    def test_power_collision_has_different_exact_finite_answers(self):
        unit = F(2) ** -133
        left = retained((8, 3), unit)
        right = retained((8, 5), unit)
        self.assertEqual(left.payload, right.payload)
        self.assertNotEqual(left.exceptions, right.exceptions)
        answer = emit(left, ((0, 1),), E4, -140)
        self.assertEqual(value(answer.payload[0], E4) * F(2) ** -140, F(7, 2) * unit)
        self.assertEqual((answer.exception_reads, answer.prefix_inspections), (1, 1))
        with self.assertRaises(FiniteRefused) as refused:
            emit(right, ((0, 1),), E4, -140)
        self.assertEqual(refused.exception.reason, 'power_range')

    def test_high_precision_originals_defeat_lossless_fp8_control(self):
        d = (0x3f90, 0x3f89, 0x3f90, 0x3f89)
        g = (0x3f90, 0x3f70, 0x3f90, 0x3f89)
        left, right = retained(d), retained(g)
        self.assertEqual(left.payload, right.payload)
        for ws in (d, g):
            self.assertIsNone(exact_prepare(ws, F(3, 32), source_id='same', epoch=3))
        self.assertEqual(emit(right, ((0, 1),)).exception_reads, 1)
        with self.assertRaises(FiniteRefused):
            emit(left, ((0, 1),))

    def test_lazy_own_frame_precision_and_nonpower_range_paths(self):
        cache = retained((0x3f90, 0x3f89))
        self.assertEqual(emit(cache, ((0, 0), (0, 1)), cache.format, cache.scale).exception_reads, 0)
        for name, scale, reason in ((E5, -16, 'precision_grid'), (E4, -9, 'nonpower_range')):
            with self.assertRaises(FiniteRefused) as refused:
                emit(cache, ((0, 1), (0, 0)), name, scale)
            self.assertEqual((refused.exception.reason, refused.exception.exception_reads,
                              refused.exception.prefix_inspections), (reason, 0, 0))

    def test_duplicate_coordinates_fetch_once_and_pay_prefix_scan(self):
        cache = retained((0x3f90, 0x3f70, 0x3f90, 0x3f89))
        answer = emit(cache, ((0, 1), (0, 1), (0, 1)))
        self.assertEqual((answer.exception_reads, answer.prefix_inspections), (1, 1))
        self.assertEqual(answer.payload, answer.payload[:1] * 3)
        with self.assertRaises(FiniteRefused) as refused:
            emit(cache, ((0, 1), (0, 1), (0, 3)))
        self.assertEqual((refused.exception.exception_reads, refused.exception.prefix_inspections), (2, 4))

    def test_virtual_upper_anchor_and_gradual_subnormal_recovery(self):
        upper = point(F(2) ** 128, 0x7f7f)
        self.assertEqual((anchor(upper.value), upper.delta, recover(upper)), (0x7f80, -1, 0x7f7f))
        lower = point(F(2) ** -131, 3)
        self.assertEqual((lower.delta, recover(lower)), (-1, 3))
        self.assertEqual(recover(point(-F(2) ** -131, 0x8003)), 0x8003)
        for word in (0x7f80, 0x7fc0, -1, 1.0):
            with self.assertRaises(ValueError):
                point(F(1), word)

    def test_bindings_tolerance_and_coordinates_are_checked(self):
        cache = retained((0x3f90, 0x3f89))
        for kwargs in (dict(epsilon=cache.epsilon * 2, expected_bindings=(('same', 3),)),
                       dict(epsilon=cache.epsilon, expected_bindings=(('same', 4),))):
            with self.assertRaises(Refused):
                query((cache,), ((0, 1),), E5, -16, **kwargs)
        for coordinate in ((0, -1), (1, 0), (0, 2), (False, 1)):
            with self.assertRaises(Refused):
                emit(cache, (coordinate,))
        with self.assertRaises(ValueError):
            prepare(encode((0x3f80,), F(1, 16), source_id='x'), ())

    def test_signed_logical_integer_and_numerically_lossless_control(self):
        for sign in (0, 0x8000):
            cache = retained(tuple(w | sign for w in (0x3f90, 0x3f70, 0x3f89)))
            answer = emit(cache, ((0, 1),), 'symmetric_int4', -3)
            self.assertEqual(value(answer.payload[0], 'symmetric_int4'), -7 if sign else 7)
            self.assertEqual(len(answer.payload), 1)
        unit = F(2) ** -133
        exact = exact_prepare((8, 3), unit, source_id='exact', epoch=3)
        self.assertIsNotNone(exact)
        answer = exact_query((exact,), ((0, 1),), E4, -140, epsilon=unit,
                             expected_bindings=(('exact', 3),))
        self.assertEqual(value(answer.payload[0], E4) * F(2) ** -140, 3 * unit)


if __name__ == '__main__':
    unittest.main()
