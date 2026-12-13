"""Grouping boundaries and stronger planner controls."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from packet_grouping import checked_choices, greedy_plan, optimal_plan, panel_plan


class PacketGroupingTests(unittest.TestCase):
    def test_empty_and_one_unit(self):
        self.assertEqual(greedy_plan([]), ())
        self.assertEqual(optimal_plan([]), ((), (0,)))
        self.assertEqual(optimal_plan([(1,)]), (((0, 1),), (1, 0)))

    def test_domino_phase_changes_without_count_change(self):
        original = [(1, 2)] * 4 + [(1,)]
        changed = [(1,)] + original[1:]
        self.assertEqual(greedy_plan(original), ((0, 2), (2, 2), (4, 1)))
        self.assertEqual(greedy_plan(changed), ((0, 1), (1, 2), (3, 2)))

    def test_one_domino_changes_one_packet(self):
        self.assertEqual(len(greedy_plan([(1, 2), (1,)])), 1)
        self.assertEqual(len(greedy_plan([(1,), (1,)])), 2)

    def test_third_length_requires_stronger_control(self):
        choices = [(1, 2), (1, 4), (1,), (1,), (1,)]
        self.assertEqual(len(greedy_plan(choices)), 4)
        plan, values = optimal_plan(choices)
        self.assertEqual(plan, ((0, 1), (1, 4)))
        self.assertEqual(values[0], 2)

    def test_panel_control_pays_for_lost_crossings(self):
        choices = [(1, 2), (1, 4), (1,), (1,), (1,)]
        self.assertEqual(panel_plan(choices, 4), ((0, 2), (2, 1), (3, 1), (4, 1)))
        self.assertEqual(len(panel_plan([(1,)] + choices[1:], 4)), 5)

    def test_invalid_fallback_and_order(self):
        for choices in (None, [()], [(2,)], [(1, 1)], [(2, 1)]):
            with self.subTest(choices=choices), self.assertRaises(ValueError):
                checked_choices(choices)

    def test_invalid_length_and_boundary(self):
        for choices in ([(True,)], [(1.0,)], [(0,)], [(1, 2)]):
            with self.subTest(choices=choices), self.assertRaises(ValueError):
                greedy_plan(choices)

    def test_invalid_panel_width(self):
        for width in (0, -1, True, 1.0):
            with self.subTest(width=width), self.assertRaises(ValueError):
                panel_plan([(1,)], width)


if __name__ == "__main__":
    unittest.main()
