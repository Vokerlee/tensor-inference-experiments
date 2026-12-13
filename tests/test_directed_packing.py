"""Finite contracts for static-plan compilation and declared source records."""

import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from directed_packing import (compile_plans, guarded_record, native_case, polynomial,
                              profile, small_support_range, validate_plans)


class DirectedPackingTests(unittest.TestCase):
    def setUp(self):
        self.items = [dict(window=0, position=0, cells=[0, 1]), dict(window=0, position=1, cells=[2])]
        self.plans = [[dict(window=0, position=0, merge=merge), dict(window=0, position=1, merge=False)]
                      for merge in (True, False)]
        self.costs = {(0,): 272, (1,): 528, (0, 0): 528, (0, 1): 1040, (1, 0): 1040, (1, 1): 1040}

    def test_generic_polynomial(self):
        c = compile_plans(self.items, self.plans, self.costs, 3)
        for a in (0, 1):
            for b in (0, 1):
                for tail in (0, 1):
                    phases = [a, b, tail]
                    self.assertEqual(polynomial(c, phases), profile(self.items, self.plans, self.costs, phases)['difference'])
        self.assertEqual(c['constant'], -16)
        self.assertEqual(small_support_range(c, 3)['interval'], [-16, 240])

    def test_identical_cancellation_and_cap(self):
        c = compile_plans(self.items, [self.plans[0]] * 2, self.costs, 3)
        self.assertEqual(small_support_range(c, 3)['interval'], [0, 0])
        self.assertIsNone(small_support_range(dict(constant=0, unary=[[i, 1] for i in range(13)], pairs=[], independent=[0, 13]), 13))

    def test_coverage_and_source_rejections(self):
        for plans, count in (([self.plans[0][:-1], self.plans[1]], 3), (self.plans, 2)):
            with self.assertRaises(ValueError):
                validate_plans(self.items, plans, count)
        with self.assertRaises(ValueError):
            profile(self.items, self.plans, self.costs, [0, 0, 2])

    def test_tail_bool_and_duplicate_rejections(self):
        for position, value in ((1, True), (0, 1)):
            plans = copy.deepcopy(self.plans)
            plans[0][position]['merge'] = value
            with self.assertRaises(ValueError):
                validate_plans(self.items, plans, 3)
        with self.assertRaises(ValueError):
            validate_plans(self.items * 2, self.plans, 3)

    def test_table_rejection(self):
        for costs in ({(0,): 1}, {**self.costs, (0,): -1}):
            with self.assertRaises(ValueError):
                compile_plans(self.items, self.plans, costs, 3)

    def test_symmetric_breakpoints(self):
        for filler, phases, error in (('ones', [1], 1 / 128), ('ones', [0, 1], 1 / 4), ('zeros', [1], 0)):
            n = native_case('symmetric8', filler, phases)
            self.assertEqual(n['error'], error)
            self.assertFalse(guarded_record(n, error)['failed'])
            if error:
                self.assertTrue(guarded_record(n, 0)['failed'])

    def test_affine_breakpoints_and_abi(self):
        n = native_case('zero-point8', 'ones', [0])
        self.assertEqual(n['error'], 1 / 256)
        self.assertEqual(guarded_record(n, 0)['mode'], 1)
        self.assertEqual(guarded_record(n, 1 / 256)['mode'], 2)
        self.assertEqual(native_case('zero-point8', 'zeros', [0, 1])['error'], 0)

    def test_frustrated_cycle_abstention(self):
        c = dict(constant=0, unary=[[0, 0]], pairs=[[0, 1, 1]], independent=[-1, 2])
        result = small_support_range(c, 2)
        self.assertEqual(result['interval'], [0, 1])
        self.assertEqual(result['independent_endpoints_attained'], [False, False])


if __name__ == '__main__':
    unittest.main()
