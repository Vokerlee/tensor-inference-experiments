"""Boundary and strong-control tests; full evidence has a separate auditor."""

from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from native_grouping import choices, family, kernel, observer, plan, quantize


class NativeGroupingTests(unittest.TestCase):
    def test_covering_and_zero_scale(self):
        self.assertEqual(quantize([0]), (1, (0,), (0,)))
        self.assertEqual(quantize([1])[0], Fraction(1, 4))
        self.assertEqual(quantize([64])[0], 16)

    def test_signed_ties_and_inherited_scale(self):
        self.assertEqual(quantize([Fraction(-1, 2), Fraction(1, 2)], 1)[1], (0, 0))
        self.assertEqual(quantize([6, 1], 1)[2], (6, 1))

    def test_invalid_quantizer_domain(self):
        for values, scale in (([], None), ([True], None), ([1.0], None), ([8], 1), ([0], 0)):
            with self.subTest(values=values, scale=scale), self.assertRaises(ValueError):
                quantize(values, scale)

    def test_observer_joins_after_one_unit(self):
        source = family(1)
        first, second = observer(source, 64), observer(source, Fraction(129, 2))
        self.assertNotEqual(first[0], second[0])
        self.assertEqual(first[1:], second[1:])
        self.assertEqual(source, (64, 1, 1, 1, 1))

    def test_full_only_and_stronger_planners(self):
        source = family(2)
        count = []
        for initial in (64, Fraction(129, 2)):
            options = choices(source, observer(source, initial))
            count.append(len(plan(options, "greedy")))
            self.assertEqual(len(plan(options, "optimal")), 3)
            self.assertEqual(len(plan(options, "lookahead")), 3)
        self.assertEqual(count, [5, 3])

    def test_internal_underfill_removes_phase_gap(self):
        source = family(2)
        for initial in (64, Fraction(129, 2)):
            options = choices(source, observer(source, initial), underfill=True)
            self.assertEqual(len(plan(options, "greedy")), 3)
        packet = kernel(4, [1, 1, 1])
        self.assertEqual(packet["partial"], 384)
        self.assertEqual(packet["codes"][-128:], (0,) * 128)

    def test_alignment_is_a_material_control(self):
        source = family(2)
        for alignment, expected in (("four", [5, 5]), ("both", [5, 6])):
            counts = [len(plan(choices(source, observer(source, initial), alignment=alignment), "greedy"))
                      for initial in (64, Fraction(129, 2))]
            self.assertEqual(counts, expected)

    def test_invalid_family_packet_and_policy(self):
        for size in (0, 33, True):
            with self.assertRaises(ValueError):
                family(size)
        with self.assertRaises(ValueError):
            kernel(3, [1])
        with self.assertRaises(ValueError):
            kernel(1, [1.0])
        with self.assertRaises(ValueError):
            plan([], "unknown")


if __name__ == "__main__":
    unittest.main()
