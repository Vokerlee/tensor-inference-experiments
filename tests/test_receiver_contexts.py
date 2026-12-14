"""Eight finite arithmetic/interface contracts; run only in the bounded job."""

from dataclasses import replace
from fractions import Fraction as F
import unittest

from receiver_contexts import (
    Cache, Refused, T, common_actions, decode_label, evaluate, label,
    native_value, nearest_grid, observations, power, prepare, read,
    represented, round_odd, round_word, trace,
)


def row(value):
    return [0, round_word(value, 8)] + [0] * 126


def biases(value, precision=8):
    return [round_word(F(57344), precision), round_word(value, precision)] + [0] * 126


class ReceiverContextContracts(unittest.TestCase):
    def test_native_rounding_ties_and_subnormals(self):
        self.assertEqual(round_word(1 + power(-8), 8), 0x3F80)
        self.assertEqual(round_word(1 + power(-24), 24), 0x3F800000)
        self.assertEqual(round_word(T + power(-12), 8), 0x3D80)
        self.assertEqual(round_word(T + 129 * power(-19), 8), 0x3D81)
        for precision, minimum in [(8, -133), (24, -149)]:
            self.assertEqual(round_word(power(minimum), precision), 1)
            self.assertEqual(round_word(power(minimum - 1), precision), 0)
            self.assertEqual(native_value(round_word(-power(minimum), precision), precision), -power(minimum))
            with self.assertRaises(Refused):
                round_word(power(128), precision)

    def test_cache_payload_round_trip_and_label_edges(self):
        for precision, count, size in [(8, 1793, 184), (24, 5889, 216)]:
            sources = [0, 0x3F80, 0xBF80, 1, 0x8001, 0x80, 0x8080, 0x3D00] * 16
            cache = prepare(sources, precision, source_id='source', epoch=3)
            self.assertEqual(len(cache.frame), size)
            self.assertEqual(read(cache, precision, source_id='source', epoch=3),
                             tuple(represented(word, precision) for word in sources))
            self.assertEqual(decode_label(255, precision), 0)
            self.assertEqual(decode_label(label(0xBF80, precision), precision), 0xBF80)
            with self.assertRaises(Refused):
                decode_label(count, precision)
            with self.assertRaises(Refused):
                prepare([0x4000], precision, source_id='outside')

    def test_binding_header_and_padding_refusals(self):
        cache = prepare([0], 8, source_id='source', epoch=2)
        for identity, epoch, precision in [('wrong', 2, 8), ('source', 3, 8), ('source', 2, 24)]:
            with self.assertRaises(Refused):
                read(cache, precision, source_id=identity, epoch=epoch)
        malformed = bytearray(cache.frame)
        malformed[4] = 0
        with self.assertRaises(Refused):
            read(replace(cache, frame=bytes(malformed)), 8, source_id='source', epoch=2)
        malformed = bytearray(cache.frame)
        malformed[-1] |= 128
        with self.assertRaises(Refused):
            read(replace(cache, frame=bytes(malformed)), 8, source_id='source', epoch=2)
        self.assertEqual(set(Cache.__dataclass_fields__), {'source_id', 'epoch', 'frame'})

    def test_valid_context_preserves_observation_and_common_masks(self):
        for precision in (8, 24):
            delta = power(-4 - precision)
            source = row(F(129, 128) * delta)
            cache = prepare(source, precision, source_id='source')
            original = trace(source, precision, F(1), biases(T, precision))
            actual = evaluate(cache, precision, F(1), biases(T, precision), source_id='source', epoch=0)
            self.assertEqual(observations(original['outputs'], precision), observations(actual['outputs'], precision))
            expected = common_actions(original['outputs'], precision)
            obtained = common_actions(actual['outputs'], precision, force_stars=True)
            self.assertEqual([expected[name]['mask'] for name in expected], [obtained[name]['mask'] for name in obtained])
            self.assertEqual(expected['e4m3fn']['mask'], '0' * 64)

    def test_nearest_source_rounding_can_falsely_permit_e4(self):
        delta = power(-12)
        source = row(F(129, 128) * delta)
        alternative = row(nearest_grid(native_value(source[1], 8), delta / 2))
        original = common_actions(trace(source, 8, F(1), biases(T))['outputs'], 8)
        wrong = common_actions(trace(alternative, 8, F(1), biases(T))['outputs'], 8)
        self.assertEqual(original['e4m3fn']['mask'], '0' * 64)
        self.assertNotEqual(wrong['e4m3fn']['mask'], '0' * 64)

    def test_gain_menu_refusals_have_actual_counterexamples(self):
        delta = power(-12)
        for value, gain in [(F(127, 128) * delta, F(2)), (F(7, 4) * delta, F(5, 8))]:
            source = row(value)
            cache = prepare(source, 8, source_id='source')
            with self.assertRaises(Refused):
                evaluate(cache, 8, gain, biases(T), source_id='source', epoch=0)
            alternative = read(cache, 8, source_id='source', epoch=0)
            truth = common_actions(trace(source, 8, gain, biases(T))['outputs'], 8)
            wrong = common_actions(trace(alternative, 8, gain, biases(T))['outputs'], 8)
            self.assertEqual(truth['e4m3fn']['mask'], '0' * 64)
            self.assertNotEqual(wrong['e4m3fn']['mask'], '0' * 64)

    def test_bias_and_arithmetic_model_are_part_of_the_contract(self):
        delta = power(-12)
        source = row(F(7, 8) * delta)
        cache = prepare(source, 8, source_id='source')
        wide = biases(T + delta / 4, 24)
        with self.assertRaises(Refused):
            evaluate(cache, 8, F(1), wide, source_id='source', epoch=0)
        represented_words = read(cache, 8, source_id='source', epoch=0)
        truth = trace(source, 8, F(1), wide, wide_bias=True)
        wrong = trace(represented_words, 8, F(1), wide, wide_bias=True)
        self.assertEqual(common_actions(truth['outputs'], 8)['e4m3fn']['mask'], '0' * 64)
        self.assertNotEqual(common_actions(wrong['outputs'], 8)['e4m3fn']['mask'], '0' * 64)
        source = row(power(-13))
        coarse = trace(source, 8, F(1), biases(T))
        fine = trace(source, 24, F(1), biases(T, 24))
        self.assertNotEqual(common_actions(coarse['outputs'], 8)['e4m3fn']['mask'], '0' * 64)
        self.assertEqual(common_actions(fine['outputs'], 24)['e4m3fn']['mask'], '0' * 64)

    def test_coarser_rto_merges_distinguishable_sources(self):
        delta = power(-12)
        lower, upper = F(127, 128) * delta, F(129, 128) * delta
        self.assertEqual(round_odd(lower, delta), round_odd(upper, delta))
        left = common_actions(trace(row(lower), 8, F(1), biases(T))['outputs'], 8)
        right = common_actions(trace(row(upper), 8, F(1), biases(T))['outputs'], 8)
        self.assertNotEqual(left['e4m3fn']['mask'], '0' * 64)
        self.assertEqual(right['e4m3fn']['mask'], '0' * 64)


if __name__ == '__main__':
    unittest.main()
