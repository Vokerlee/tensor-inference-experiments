"""Word-exact source retention and late-query contracts for known codec controls."""

from dataclasses import fields
from fractions import Fraction as F
import inspect
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from finite_native_cache import prepare as witness_prepare
from lossless_source_cache import (
    WordCache, QueryRefused, frames, materialize, prepare, query,
)
from safe_retargeting import Refused
from scalar_witnesses import encode

E4, E5 = 'e4m3fn', 'e5m2'


def emit(cache, coordinates, epsilon=F(0), name=E5, scale=0):
    return query((cache,), coordinates, name, scale, epsilon=epsilon,
                 expected_bindings=((cache.source_id, cache.epoch),))


class LosslessSourceContracts(unittest.TestCase):
    def test_all_prefix_widths_and_unaligned_roundtrips(self):
        for width in range(17):
            ws = (0, 0 if not width else 1 << (width - 1), 0, 0, 0)
            for frame in frames(ws):
                cache = WordCache('width', 0, frame)
                answer = materialize((cache,), tuple((0, i) for i in range(len(ws))),
                                     expected_bindings=(('width', 0),))
                self.assertEqual(answer.payload, struct.pack('<5H', *ws))
            self.assertEqual(frames(ws)[1][3], width)

    def test_complete_frame_size_selection_and_tie_order(self):
        cases = [((0x0001, 0x3f81, 0xbf82, 0x7f7f), 0),
                 ((0x3f80, 0x3f81, 0x3f82, 0x3f83) * 32, 1),
                 ((0x3f80, 0xbf80) * 64, 2)]
        for ws, expected in cases:
            cache = prepare(ws, source_id='mode')
            self.assertEqual(cache.frame[0], expected)
            options = frames(ws)
            self.assertEqual(cache.frame, min(enumerate(options), key=lambda x: (len(x[1]), x[0]))[1])
        self.assertEqual(prepare((0x3f80,), source_id='tie').frame[0], 0)
        tie = frames((0x3f80, 0x3f88))
        self.assertEqual(len(tie[0]), len(tie[1]))
        self.assertEqual(prepare((0x3f80, 0x3f88), source_id='tie').frame[0], 0)

    def test_minimal_state_source_free_api_and_late_epsilon(self):
        cache = prepare((0x3f89, 0x3f89), source_id='late')
        self.assertEqual(tuple(f.name for f in fields(WordCache)), ('source_id', 'epoch', 'frame'))
        self.assertNotIn('epsilon', inspect.signature(prepare).parameters)
        self.assertEqual(tuple(inspect.signature(query).parameters),
                         ('groups', 'coordinates', 'name', 'scale', 'epsilon', 'expected_bindings'))
        with self.assertRaises(QueryRefused):
            emit(cache, ((0, 0),), F(1, 16), scale=-15)
        self.assertEqual(emit(cache, ((0, 0),), F(3, 32), scale=-15).payload, bytes((120,)))

    def test_signed_zero_and_original_raw_materialization(self):
        ws = (0, 0x8000, 1, 0x8001, 0x7f7f, 0xff7f)
        cache = prepare(ws, source_id='raw', epoch=3)
        coords = ((0, 5), (0, 0), (0, 1), (0, 5))
        answer = materialize((cache,), coords, expected_bindings=(('raw', 3),))
        self.assertEqual(answer.payload, struct.pack('<4H', ws[5], ws[0], ws[1], ws[5]))
        zero = prepare((0, 0x8000), source_id='zero')
        self.assertEqual(emit(zero, ((0, 0), (0, 1))).payload, bytes(2))

    def test_random_access_charges_only_touched_byte_spans(self):
        ws = (0x3f80, 0x3f81, 0x3f82, 0x3f83) * 32
        cache = prepare(ws, source_id='span')
        answer = emit(cache, ((0, 127),), F(1, 32), name=E4)
        self.assertEqual(answer.trace.accesses, ((0, 1, 2, 3, 4, 5, 37),))
        self.assertEqual((answer.trace.decoded_words, answer.trace.decisions), (1, 1))

    def test_duplicates_memo_and_first_failure_stop(self):
        cache = prepare((0x3f80, 0xbf80) * 64, source_id='memo')
        answer = emit(cache, ((0, 0), (0, 0), (0, 1)))
        self.assertEqual(answer.payload, bytes((60, 60, 188)))
        self.assertEqual((answer.trace.decoded_words, answer.trace.decisions), (2, 2))
        self.assertEqual(answer.trace.accesses, (tuple(range(10)),))
        cache = prepare((0x3f80, 0x3f81, 0x3f82, 0x3f83) * 32, source_id='stop')
        with self.assertRaises(QueryRefused) as refused:
            emit(cache, ((0, 0), (0, 1), (0, 127)), name=E4)
        self.assertEqual(refused.exception.trace.accesses, (tuple(range(7)),))
        self.assertEqual(refused.exception.trace.decisions, 2)

    def test_source_length_binding_and_query_validation(self):
        for ws in ((), (0,) * 65536, (0x7f80,), (-1,), (1.0,), (True,)):
            with self.assertRaises(ValueError):
                prepare(ws, source_id='bad')
        for identity, epoch in (('', 0), ('id', -1), ('id', True)):
            with self.assertRaises(ValueError):
                prepare((0,), source_id=identity, epoch=epoch)
        cache = prepare((0x3f80,), source_id='id', epoch=3)
        with self.assertRaises(Refused):
            query((cache,), ((0, 0),), E5, 0, epsilon=F(0), expected_bindings=(('id', 4),))
        for coordinate in ((0, -1), (0, 1), (1, 0), (False, 0)):
            with self.assertRaises(Refused):
                emit(cache, (coordinate,))
        with self.assertRaises(Refused):
            emit(cache, ((0, 0),), -F(1))

    def test_relaxed_budget_separates_identical_fixed_budget_witnesses(self):
        pairs = []
        for raw in (0x3f89, 0x3f8f):
            group = encode((raw,) * 128, F(1, 16), source_id='same')
            pairs.append(witness_prepare(group, (raw,) * 128))
        self.assertEqual(*pairs)
        self.assertEqual(pairs[0].exceptions, b'')
        left, right = (prepare((raw,) * 128, source_id='same') for raw in (0x3f89, 0x3f8f))
        self.assertNotEqual(left.frame, right.frame)
        self.assertEqual(len(left.frame), 6)
        emit(left, ((0, 0),), F(3, 32), scale=-15)
        with self.assertRaises(QueryRefused):
            emit(right, ((0, 0),), F(3, 32), scale=-15)


if __name__ == '__main__':
    unittest.main()
