"""Access/order and malformed-source controls for logical cut decoding."""

from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from streaming_threshold import pack_forward, packed_cut, reverse_cut


class StreamingThresholdTests(unittest.TestCase):
    def test_complete_small_words_and_thresholds(self):
        for length in range(7):
            for bits in product((0, 1), repeat=length):
                for threshold in range(2 * length + 2):
                    expected = max((i for i in range(length + 1)
                                    if length - i + sum(bits[i:]) >= threshold),
                                   default=-1)
                    self.assertEqual(reverse_cut(length, reversed(bits), threshold), expected)
                    self.assertEqual(packed_cut(*pack_forward(bits), threshold), expected)

    def test_wrong_order_is_detectable(self):
        self.assertNotEqual(reverse_cut(2, iter((0, 1)), 2),
                            reverse_cut(2, iter((1, 0)), 2))

    def test_no_source_copy_required(self):
        class Once:
            def __init__(self):
                self.used = False

            def __iter__(self):
                if self.used:
                    raise RuntimeError("repeated source access")
                self.used = True
                yield from (0, 1)

        self.assertEqual(reverse_cut(2, Once(), 2), 0)

    def test_source_length_is_checked_even_after_answer_found(self):
        for values in ((1,), (1, 0, 1)):
            with self.assertRaises(ValueError):
                reverse_cut(2, iter(values), 0)

    def test_bit_domains(self):
        for value in (-1, 2, True, 0.0, "1"):
            with self.assertRaises(ValueError):
                pack_forward(iter((value,)))
            with self.assertRaises(ValueError):
                reverse_cut(1, iter((value,)), 0)

    def test_length_domains(self):
        for length in (-1, True, 1.0):
            with self.assertRaises(ValueError):
                reverse_cut(length, iter(()), 0)
            with self.assertRaises(ValueError):
                packed_cut(length, 0, 0)

    def test_threshold_domains(self):
        for threshold in (-1, True, 1.0):
            with self.assertRaises(ValueError):
                reverse_cut(0, iter(()), threshold)

    def test_packed_word_domains(self):
        for word in (-1, 4, True, 0.0):
            with self.assertRaises(ValueError):
                packed_cut(2, word, 1)


if __name__ == "__main__":
    unittest.main()
