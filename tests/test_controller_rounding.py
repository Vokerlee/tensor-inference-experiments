"""Rounding boundaries, access premises and offline-potential controls."""

from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from controller_rounding import (
    RULES, coupling_potential, half_update, hysteretic_mode, input_potential,
)


class ControllerRoundingTests(unittest.TestCase):
    def test_rounding_rules_against_exact_rationals(self):
        for state in range(16):
            for observation in range(16):
                value = Fraction(state + observation, 2)
                self.assertEqual(half_update(state, observation, "nearest-even"), round(value))
                outcomes = [half_update(state, observation, "stochastic", coin=c) for c in (0, 1)]
                self.assertEqual(Fraction(sum(outcomes), 2), value)
                self.assertLessEqual(min(state, observation), min(outcomes))
                self.assertGreaterEqual(max(state, observation), max(outcomes))

    def test_shared_coin_keeps_order(self):
        for lower in range(8):
            for upper in range(lower, 8):
                for observation in range(8):
                    for coin in (0, 1):
                        self.assertLessEqual(
                            half_update(lower, observation, "stochastic", coin=coin),
                            half_update(upper, observation, "stochastic", coin=coin))

    def test_nearest_even_deadband(self):
        self.assertEqual([half_update(x, 1, "nearest-even") for x in (0, 1, 2)], [0, 1, 2])

    def test_potential_self_loop_and_dyadic_boundary(self):
        self.assertEqual(coupling_potential(0), 0)
        self.assertEqual(coupling_potential(1), 2)
        self.assertEqual(coupling_potential(3), Fraction(7, 2))
        self.assertEqual(coupling_potential(256), 10)
        self.assertEqual(input_potential(1), 1)

    def test_hysteresis_retains_distinct_modes_at_exact_common_statistic(self):
        self.assertEqual([hysteretic_mode(8, q, 6, 10) for q in (0, 1)], [0, 1])
        self.assertEqual(hysteretic_mode(6, 1, 6, 10), 1)
        self.assertEqual(hysteretic_mode(10, 0, 6, 10), 0)
        self.assertEqual(hysteretic_mode(5, 1, 6, 10), 0)
        self.assertEqual(hysteretic_mode(11, 0, 6, 10), 1)

    def test_source_integer_domains(self):
        for invalid in (-1, True, 0.0, "1"):
            with self.assertRaises(ValueError):
                half_update(invalid, 0, "floor")
            with self.assertRaises(ValueError):
                half_update(0, invalid, "floor")
            with self.assertRaises(ValueError):
                coupling_potential(invalid)
            with self.assertRaises(ValueError):
                input_potential(invalid)

    def test_rule_coin_and_phase_domains(self):
        with self.assertRaises(ValueError):
            half_update(0, 0, "unknown")
        for invalid in (-1, 2, True, 0.0):
            with self.assertRaises(ValueError):
                half_update(0, 0, "stochastic", coin=invalid)
        for rule in RULES:
            with self.assertRaises(ValueError):
                half_update(0, 0, rule, step=-1)

    def test_hysteresis_domains(self):
        for args in ((8, 2, 6, 10), (8, True, 6, 10), (8, 0, 10, 6), (8, 0, 6, 6)):
            with self.assertRaises(ValueError):
                hysteretic_mode(*args)


if __name__ == "__main__":
    unittest.main()
