"""Eight finite observation-contract checks; no learned model dependency."""

from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepared_probability import Codebook, Profile, e4m3_book, quotient_certificate


class PreparedProbabilityTests(unittest.TestCase):
    def setUp(self):
        self.book = e4m3_book()

    def test_domain_and_scale(self):
        with self.assertRaises(ValueError):
            Profile(self.book, [-1])
        p = Profile(self.book, [F(1, 2)])
        with self.assertRaises(ValueError):
            p.query(1, identity='wrong-scale')
        with self.assertRaises(ValueError):
            Codebook([0, 1, 1], [True, False])

    def test_identity(self):
        p = Profile(self.book, [0, self.book.midpoints[0], 1])
        self.assertEqual(p.query(1)[0], 0)
        self.assertEqual(p.direct(1), 0)

    def test_cap(self):
        p = Profile(self.book, [F(1, 2)])
        self.assertIsNone(p.query(self.book.cap))
        self.assertIsNone(p.query(self.book.cap + 1))

    def test_tie(self):
        b = self.book.midpoints[0]
        p = Profile(self.book, [b])
        self.assertEqual(p.query(1)[0], 0)
        k = (1 + self.book.cap) / 2
        self.assertEqual(p.query(k)[0], p.direct(k))
        self.assertGreater(p.query(k)[0], 0)

    def test_clipping(self):
        for b in self.book.midpoints[:2]:
            p = Profile(self.book, [b * F(99, 100)], upper=b)
            k = min(F(101, 100), (1 + self.book.cap) / 2)
            self.assertEqual(p.query(k)[0], p.direct(k))

    def test_bucket(self):
        p = Profile(self.book, self.book.midpoints)
        for i in range(17):
            k = 1 + (self.book.cap - 1) * F(i, 17)
            self.assertGreaterEqual(p.query(k, bucketed=True)[0], p.query(k)[0])

    def test_normalizers(self):
        args = (F(1001, 1000), 0, [F(1), F(1, 2)], [F(1), F(1, 2)], [F(1)], [F(1)], [F(1)])
        self.assertTrue(quotient_certificate(*args, 'matched')['exact_codes'])
        self.assertFalse(quotient_certificate(*args, 'raw')['exact_codes'])

    def test_packets(self):
        p = Profile(self.book, [0] * 128 + [1] * 128)
        self.assertEqual(p.packet_bounds(1)['interval'], [1, 1])
        with self.assertRaises(ValueError):
            p.packet_bounds(1, packet=127)


if __name__ == '__main__':
    unittest.main()
