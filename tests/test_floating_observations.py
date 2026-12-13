"""Boundary contracts; complete source evidence is checked by the separate audit."""

from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_floating_observations import direct_error
from floating_observations import (BOOKS, E4, E5, I4, covering, merge_fixed,
    merge_late, observe, observe_late, power, representation_error)
from numerical_packet_values import Mode, evaluate


class FloatingObservationContracts(unittest.TestCase):
    def test_source_domain(self):
        for value in (F(1, 3), power(-134), power(128), 1.0):
            with self.assertRaises(ValueError):
                observe((value,), F(0))
        with self.assertRaises(ValueError):
            observe((F(1),), -F(1))

    def test_gradual_subnormal_and_zero(self):
        state = observe((power(-133), -power(-133)), F(0))
        self.assertEqual((state.maximum, state.failure, state.required_precision),
                         (power(-133), -132, 1))
        self.assertIsNone(observe((F(0),), F(0)).failure)
        self.assertIsNone(observe((F(1),), F(2)).failure)

    def test_fixed_merge_and_tolerance_binding(self):
        a, b, c = [observe((v,), power(-26)) for v in (F(1), F(9, 8), power(-133))]
        self.assertEqual(merge_fixed(a, a), a)
        self.assertEqual(merge_fixed(merge_fixed(a, b), c), merge_fixed(a, merge_fixed(b, c)))
        with self.assertRaises(ValueError):
            merge_fixed(a, observe((F(1),), F(0)))

    def test_finite_codebook_boundaries(self):
        for book in (E4, E5):
            for value in (F(0), power(book.quantum - 1), power(book.quantum),
                          F(book.maximum), F(book.maximum + 1), F(-book.maximum - 1)):
                self.assertEqual(representation_error(value, book, 0),
                                 direct_error((value,), book.name, 0))

    def test_late_merge_and_saturating_queries(self):
        left, right = (F(1), power(-133)), (F(9, 8), power(-25))
        whole = observe_late(left + right)
        self.assertEqual(merge_late(observe_late(left), observe_late(right)), whole)
        for book in BOOKS:
            for shift in range(-2, 3):
                scale = covering(whole.maximum, book) + shift
                self.assertEqual(whole.error(book, scale),
                                 direct_error(left + right, book.name, scale))

    def test_missing_query_requires_guard(self):
        values = ((F(225, 32), F(1, 2)), (F(225, 32), F(3, 4)))
        summaries = [observe_late(v, (I4,)) for v in values]
        self.assertEqual(summaries[0], summaries[1])
        for source, expected, summary in zip(values, (F(1, 2), F(1, 4)), summaries):
            with self.assertRaises(ValueError):
                summary.error(I4, 0)
            self.assertEqual(observe_late(source, (I4,), fine_guard=True).error(I4, 0), expected)

    def test_restriction_at_fresh_scales(self):
        values = (F(9, 8), power(-25), -F(1), power(-133))
        for book in BOOKS:
            parent = direct_error(values, book.name, covering(max(map(abs, values)), book))
            for size in range(1, len(values) + 1):
                for child in combinations(values, size):
                    error = direct_error(child, book.name, covering(max(map(abs, child)), book))
                    self.assertLessEqual(error, parent)

    def test_packet_values_and_nonuniform_control(self):
        labels = {key: observe((value,), power(-26))
                  for key, value in dict(A=power(-25), B=F(9, 8), D=F(0)).items()}
        native = evaluate(tuple(labels[c] for c in "ABBAAB"), (Mode(E4, 2, 1), Mode(E5, 2, 1)))
        self.assertEqual(native["prefixes"][-1], 4)
        weighted = evaluate((labels["D"],) * 6, (Mode(E4, 4, 3), Mode(E5, 3, 2)))
        self.assertEqual(weighted["prefixes"][-1], 4)
        self.assertLess(weighted["prefixes"][-1], 3 + 2)


if __name__ == "__main__":
    unittest.main()
