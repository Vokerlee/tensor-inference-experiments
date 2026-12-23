"""Cross-check the schedule using a per-transfer replay and exhaustive small menus."""

from itertools import product
import unittest

import numpy as np

from ltx_temporal_admission import codes, project, steps, verify_prefix
from temporal_projection_service import (
    K_PANELS, ORDINARY, Option, Prefix, compare, frontier, memory, price, winning_intervals,
)


def simulate_side(mode, count, flags, shared, keep):
    """Advance the matrix and return-port clocks separately for every block."""
    n = len(flags)
    two = mode in ("serial", "paired")
    ready = main = 0
    for i in range(count):
        main = max(main + 64, ready) + n * (2 if mode == "serial" else 1)
        size = 2 * n + ((3 * n + 1) // 2 if two else 0)
        if i == count - 1:
            ready = main + size
        elif not keep:
            ready = main + 2 * size
    early = ready
    hit = [count > 0 and (f in (mode, "zero") or (two and f != "fallback")) for f in flags]
    main = 2 * sum(hit)
    if two and count:
        fine = flags.count("fine")
        main += fine + (fine * 3 + 1) // 2
    ready = main
    for i in range(K_PANELS):
        use = sum(i >= count or not h for h in hit) + n * shared
        if not use:
            continue
        main = max(main + 64, ready) + use
        ready = main if keep else main + use * 4
    return early, main + (1 + shared) * 2 * n


class AdmissionTests(unittest.TestCase):
    def test_domain_and_ties(self):
        x = np.array([[0, 0, 0, 0], [1.25, 3.25, -2.5, 126.0],
                      [-0.5, -127.0, 1.0, 0.0], [0.1, 0.1, 0.1, 0.1]])
        first = steps(np.max(np.abs(x), axis=1))
        final = steps(np.array([1000.0, 127.0, 127.0, 1.0]))
        np.testing.assert_array_equal(first, [1., 1., 2., 2.0**-10])
        self.assertNotEqual(codes(x, first * 2)[1, 0], np.rint(codes(x, first)[1, 0] / 2))
        w = np.arange(12).reshape(4, 3) - 6
        got = verify_prefix(x, w, first, final)
        np.testing.assert_array_equal(got, codes(x, final).astype(np.int64) @ w)
        np.testing.assert_array_equal(project(x * 0, w), np.zeros_like(got))

    def test_panel_calendar(self):
        counts = dict(fine=3, coarse=2, fallback=1, zero=1)
        for sample in (counts, dict(fine=64, coarse=0, fallback=0, zero=0),
                       dict(fine=0, coarse=0, fallback=16, zero=0)):
            flags = [mode for mode, n in sample.items() for _ in range(n)]
            for mode, n, middle, keep in product((*ORDINARY, "paired"), (0, 1, 13, 71, 72),
                                                 (0, 1), (False, True)):
                self.assertEqual(price(Prefix(n, mode), sample, "local" if keep else "each", middle),
                                 simulate_side(mode, n, flags, middle, keep))

    def test_lower_envelope(self):
        p = Prefix(0, "wait")
        for a, b in product(range(1, 6), repeat=2):
            ordinary = [Option(i, (12 - i) % a + 2, p, p) for i in range(2, 10)]
            both = ordinary + [Option(i, (10 - i) % b + 1, p, p) for i in range(3, 10)]
            spans = winning_intervals(frontier(ordinary), frontier(both))
            for gap in range(24):
                def score(menu):
                    return min(max(o.early, gap) + o.remaining for o in menu)
                inside = any(l <= gap and (r is None or gap <= r) for l, r in spans)
                self.assertEqual(inside, score(ordinary) > score(both))

    def test_no_future_information_at_admission(self):
        first = compare(dict(fine=16, coarse=0, fallback=0, zero=0))
        second = compare(dict(fine=0, coarse=10, fallback=6, zero=0))
        for kind in ("each", "local"):
            for name in (*ORDINARY, "paired"):
                for key in ("first", "middle", "early"):
                    self.assertEqual(first[kind][name][key], second[kind][name][key])
        with self.assertRaises(ValueError):
            memory(65)


if __name__ == "__main__":
    unittest.main()
