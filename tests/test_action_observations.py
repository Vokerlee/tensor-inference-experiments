"""Executable contracts; independent full evidence is audited separately."""

from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from action_observations import ActionState, FORMATS, merge
from action_policy_scales import policy_scales, select
from audit_floating_observations import direct_error
from conditional_action_observer import acquire
from floating_observations import observe, power


class ActionObservationContracts(unittest.TestCase):
    def test_domain_and_binding(self):
        for epsilon in (F(0), F(-1), 0.1):
            with self.assertRaises(ValueError):
                acquire((F(1),), epsilon)
        with self.assertRaises(ValueError):
            acquire((F(1),), F(1), chunk_size=True)
        with self.assertRaises(ValueError):
            ActionState(F(1), 0, 49)
        with self.assertRaises(ValueError):
            merge(acquire((), F(1))[0], acquire((), F(2))[0])

    def test_wide_prefix_and_boundary_inference(self):
        state, trace = acquire((F(1), F(9, 8)), power(-26), chunk_size=1)
        self.assertEqual(state.kind, "e4_only")
        self.assertEqual((trace[0]["precision3_values"], trace[0]["precision4_values"]), (0, 0))
        self.assertEqual((trace[1]["precision3_values"], trace[1]["precision4_values"]), (1, 0))

    def test_precision3_pass_implies_precision4(self):
        state, trace = acquire((F(1), F(1, 16)), power(-26), chunk_size=1)
        self.assertEqual(state.kind, "both")
        self.assertEqual((trace[1]["precision3_values"], trace[1]["precision4_values"]), (1, 0))

    def test_refusal_stops_later_statistical_work(self):
        state, trace = acquire((F(17, 16), F(1), F(1)), power(-26), chunk_size=1)
        self.assertEqual(state.kind, "refuse")
        self.assertEqual(trace[1]["range_values"], 0)
        self.assertEqual(trace[1]["complete_precision_values"], 0)

    def test_chunk_and_parenthesization_contract(self):
        epsilon = power(-26)
        for values in product((F(0), F(1), F(9, 8), power(-25)), repeat=3):
            a, b, c = [acquire((x,), epsilon)[0] for x in values]
            expected = acquire(values, epsilon, chunk_size=1)[0]
            self.assertEqual(merge(merge(a, b), c), merge(a, merge(b, c)))
            self.assertEqual(merge(merge(a, b), c), expected)
            self.assertEqual(acquire(values, epsilon, chunk_size=2)[0], expected)

    def test_allowed_scale_outside_naive_core(self):
        epsilon, values = power(-26), (power(-100),)
        state = acquire(values, epsilon)[0]
        allowed = {FORMATS[0]: [-20], FORMATS[1]: []}
        self.assertEqual(policy_scales(epsilon, FORMATS[0], [-20]), (-20,))
        self.assertEqual(select(state, allowed), (FORMATS[0], -20))
        self.assertLessEqual(direct_error(values, FORMATS[0], -20), epsilon)

    def test_equal_observations_fail_after_exact_scaling(self):
        epsilon = F(1, 16)
        d, e = (F(3, 2),), (F(3, 2), F(17, 16))
        self.assertEqual(observe(d, epsilon), observe(e, epsilon))
        self.assertEqual(acquire(d, epsilon)[0], acquire(e, epsilon)[0])
        self.assertNotEqual(acquire(tuple(2 * x for x in d), epsilon)[0].kind, "refuse")
        self.assertEqual(acquire(tuple(2 * x for x in e), epsilon)[0].kind, "refuse")

    def test_deletion_is_not_a_state_inverse(self):
        epsilon = power(-26)
        d, e = (F(17, 8), F(1)), (F(17, 8), F(9, 8))
        self.assertEqual(observe(d, epsilon), observe(e, epsilon))
        self.assertEqual(acquire(d, epsilon)[0], acquire(e, epsilon)[0])
        self.assertEqual(acquire(d[1:], epsilon)[0].kind, "both")
        self.assertEqual(acquire(e[1:], epsilon)[0].kind, "e4_only")


if __name__ == "__main__":
    unittest.main()
