"""Semantic controls; independent full-product checks run on the hosted runner."""

from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quantizer_safety_composition import Query, Summary, at_least, merge_independent, observe


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.query = Query(127, 127, F(3, 8))
        self.values = (F(253, 4), F(127, 2), F(255, 4))
        self.variable = observe([(x,) for x in self.values], self.query)["summary"]

    def test_exact_query_domain(self):
        for tolerance in (0, -1, True, 0.1):
            with self.assertRaises(ValueError):
                Query(127, 127, tolerance)
        with self.assertRaises(ValueError):
            Query(0, 127, F(1, 4))

    def test_zero_and_empty_identity(self):
        zero = observe([(0,)], self.query)["summary"]
        empty = observe([()], self.query)["summary"]
        self.assertEqual(zero, empty)
        self.assertEqual(merge_independent(zero, self.variable), self.variable)
        with self.assertRaises(ValueError):
            observe([], self.query)

    def test_known_point_has_redundant_safety_field(self):
        for values in ((F(1, 2), 64), (F(255, 4),), (0,)):
            result = observe([values], self.query)["summary"]
            self.assertEqual(result.may_unsafe, at_least(result.cover, result.failure))

    def test_uncertain_atom_preserves_internal_realizability(self):
        self.assertEqual(self.variable, Summary(self.query, 0, 0, False))
        self.assertTrue(at_least(self.variable.cover, self.variable.failure))

    def test_locked_aliases_are_not_independent_copies(self):
        locked = observe([(x, x) for x in self.values], self.query)["summary"]
        independent = observe([(x, y) for x in self.values for y in self.values], self.query)["summary"]
        self.assertFalse(locked.may_unsafe)
        self.assertTrue(independent.may_unsafe)
        self.assertEqual(merge_independent(self.variable, self.variable), independent)

    def test_cover_and_failure_components_have_distinguishing_contexts(self):
        middle = observe([(F(127, 2),)], self.query)["summary"]
        upper = observe([(F(255, 4),)], self.query)["summary"]
        half = observe([(F(1, 2),)], self.query)["summary"]
        anchor = observe([(64,)], self.query)["summary"]
        self.assertTrue(merge_independent(self.variable, half).may_unsafe)
        self.assertFalse(merge_independent(middle, half).may_unsafe)
        self.assertTrue(merge_independent(self.variable, anchor).may_unsafe)
        self.assertFalse(merge_independent(upper, anchor).may_unsafe)

    def test_query_type_mismatch_is_rejected(self):
        for query in (Query(7, 127, F(3, 8)), Query(127, 128, F(3, 8)), Query(127, 127, F(1, 4))):
            with self.assertRaises(ValueError):
                merge_independent(self.variable, observe([(0,)], query)["summary"])

    def test_associative_and_commutative_merge(self):
        half = observe([(F(1, 2),)], self.query)["summary"]
        anchor = observe([(64,)], self.query)["summary"]
        self.assertEqual(merge_independent(self.variable, half), merge_independent(half, self.variable))
        self.assertEqual(merge_independent(merge_independent(self.variable, half), anchor),
                         merge_independent(self.variable, merge_independent(half, anchor)))


if __name__ == "__main__":
    unittest.main()
