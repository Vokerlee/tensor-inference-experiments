"""Check the rejection certificate against exhaustive deletion, on hosted CPU."""

from itertools import combinations
import unittest

import numpy as np

from scripts.grn_precision_crossover import bf16, hybrid, payload, quantize


class CrossoverTest(unittest.TestCase):
    def test_rounding(self):
        x = np.array([[0, -7, 0.5, 1.5, -2.5], [0, 0, 0, 0, 0]], dtype=np.float64)
        np.testing.assert_array_equal(quantize(x, 4), [[0, -7, 0, 2, -2], [0] * 5])
        np.testing.assert_array_equal(bf16(np.array([1 + 1/256, 1 + 3/256], np.float32)),
                                      [1, 1 + 1/64])

    def test_all_affordable_deletions(self):
        rng = np.random.default_rng(20261222)
        p, k, n = 9, 20, 5
        for delta in (rng.normal(size=(p, n)), np.eye(p, n), np.ones((p, n))):
            u, sigma, _ = np.linalg.svd(delta, full_matrices=False)
            tail = np.array([sum(sigma[r:] ** 2) for r in range(n + 1)])
            for width in (k, n):
                result = hybrid(u, sigma ** 2, tail, 1.0, k, width)
                for r, count, raw, bound in result["curve"]:
                    self.assertLessEqual(raw, bound)
                    feasible = [t for t in range(p + 1)
                                if payload(p, k, width, r, t) < p * (8 * k + 8)]
                    self.assertEqual(count, max(feasible))
                    for t in feasible:
                        for removed in combinations(range(p), t):
                            keep = np.delete(delta, removed, axis=0)
                            best = np.linalg.svd(keep, compute_uv=False)
                            self.assertLessEqual(bound, sum(best[r:] ** 2) + 1e-10)
