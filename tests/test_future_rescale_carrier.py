"""Eight continuation and representation contracts, without a model dependency."""

from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from future_rescale_carrier import (decode_twelve, distinguishing_factor, encode_twelve, encode_word,
                                    final_code, multiply_words, quantize_word, representative, update)
from directed_packing import from_bf16, word32


class FutureRescaleTests(unittest.TestCase):
    def test_domain_and_unused_codes(self):
        for w in (-1, 0x7f800000, 0x40000001):
            with self.assertRaises(ValueError):
                encode_word(w)
        with self.assertRaises(ValueError):
            representative(240, 1)
        self.assertEqual(encode_word(0x80000000), 0)

    def test_midpoint_ownership(self):
        self.assertEqual(encode_word(word32(float(F(1, 2**18)))), 0)
        self.assertEqual(encode_word(word32(float(F(3, 2**18)))), 3)
        self.assertEqual(encode_word(word32(1.0), 2), 239)
        self.assertEqual(encode_word(word32(2.0), 2), 255)

    def test_ordered_encoder(self):
        thresholds = [F(j, 2**18) for j in range(1, 16)]
        thresholds += [F(m) * F(2)**(e - 4) for e in range(-14, 1) for m in range(16, 32)]
        for code in (0, 1, 15, 16, 239, 240, 255):
            w = F(from_bf16(representative(code)))
            self.assertEqual(sum(t < w for t in thresholds), encode_word(representative(code) << 16))

    def test_representative_format(self):
        for code in (0, 15, 16, 239, 255):
            self.assertEqual(encode_word(representative(code) << 16), code)
            self.assertGreater(from_bf16(representative(code)), 0)

    def test_dyadic_zero_tail(self):
        self.assertEqual(final_code(239, 18, 1), 0)
        self.assertEqual(final_code(255, 19, 2), 0)
        self.assertEqual(update(255, 200), 0)

    def test_update_composition(self):
        for c in (0, 15, 16, 239, 255):
            for r, s in ((0, 0), (1, 2), (7, 11), (19, 19)):
                self.assertEqual(update(update(c, r), s), update(c, r + s))

    def test_twelve_bit_rule(self):
        self.assertEqual(encode_twelve(0x3680), 0)
        self.assertEqual(decode_twelve(encode_twelve(0x3681)), 0x3681)
        self.assertEqual(encode_twelve(0x4000), 2432)

    def test_native_distinguishing_factor(self):
        for lo in (0x3680, 0x3681, 0x3f7f, 0x3fff):
            a = distinguishing_factor(lo, lo + 1)
            self.assertEqual(quantize_word(multiply_words(lo << 16, a)), 0)
            self.assertGreater(quantize_word(multiply_words((lo + 1) << 16, a)), 0)


if __name__ == '__main__':
    unittest.main()
