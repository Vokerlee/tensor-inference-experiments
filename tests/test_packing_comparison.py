"""Directed ABI/alias/closure controls; numerical execution is hosted only."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from packing_comparison import compile_comparison, occurrences, parity_witness, point_profile, record_bytes


class PackingComparisonTests(unittest.TestCase):
    def test_native128_pairs_and_tail(self):
        rows = occurrences(3, 3, 128, 128)
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[1]["cells"], [2, 3])
        self.assertEqual(rows[-1]["cells"], [8])

    def test_group256_matches_two_native_packets(self):
        rows = occurrences(3, 3, 256, 256)
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0]["cells"], [0, 1])
        self.assertEqual(rows[0]["native_cells"], [0, 1, 2, 3])

    def test_even_channel_cell_quotient(self):
        rows = occurrences(4, 5, 256, 128)
        result = compile_comparison(rows, 128, "ones", "occurrence-cycle", 40)
        self.assertTrue(result["pair_quotient_disjoint"])
        self.assertIsNotNone(result["lower_witness"])
        self.assertIsNotNone(result["upper_witness"])

    def test_zero_and_one_fill_have_different_contrast(self):
        for filler, expected in (("ones", 112), ("zeros", 240)):
            self.assertEqual(record_bytes(128, filler, (0, 1)) -
                             record_bytes(128, filler, (0,)) - record_bytes(128, filler, (1,)), expected)

    def test_parity_conflict_is_not_an_exact_upper_bound(self):
        triangle = [[0, 1, 1], [1, 2, 1], [0, 2, 1]]
        self.assertIsNone(parity_witness(triangle, 3, True))
        self.assertEqual(parity_witness(triangle, 3, False), [0, 0, 0])

    def test_repeated_occurrences_cancel(self):
        items = [dict(window=w, position=0, cells=[0, 1]) for w in (0, 1)]
        result = compile_comparison(items, 128, "ones", "window-swap", 2)
        self.assertEqual((result["weights"], result["interval"]), ([], [0, 0]))

    def test_compiled_difference_matches_complete_point_profile(self):
        rows = occurrences(3, 4, 128, 128)
        phases = [i % 2 for i in range(12)]
        for filler in ("ones", "zeros"):
            result = compile_comparison(rows, 128, filler, "occurrence-cycle", 12)
            point = point_profile(rows, 128, filler, "occurrence-cycle", phases)
            predicted = result["kappa"] + result["factor"] * sum(w * (phases[a] ^ phases[b]) for a, b, w in result["weights"])
            self.assertEqual(point["difference"], predicted)

    def test_unsupported_geometry_is_rejected(self):
        for spec in ((3, 3, 320, 128), (3, 3, 128, 64), (2, 3, 128, 128)):
            with self.assertRaises(ValueError):
                occurrences(*spec)


if __name__ == "__main__":
    unittest.main()
