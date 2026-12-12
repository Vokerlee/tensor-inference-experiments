"""Corruption rejection and exact boundary controls for the retained report."""

from copy import deepcopy
from fractions import Fraction as F
import json
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_monotone_controller import FAMILIES, audit, exact_pair, rounded_word


class MonotoneControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((ROOT / "results/monotone-controller/report.json").read_text())

    def rejected(self, change):
        report = deepcopy(self.report)
        change(report)
        with self.assertRaises((AssertionError, ValueError)):
            audit(report)

    def test_exact_anchors(self):
        summary = audit(self.report)
        self.assertEqual((summary["families"], summary["cuts"], summary["intervals"]), (4, 16, 24))
        self.assertEqual(summary["negative_trajectories"], 278)
        self.assertEqual(summary["native_cut_word"], 0x3EFFFFFE)
        self.assertEqual(exact_pair(FAMILIES["causal"], 0x3EFFFFFD)["gap"], 1)
        self.assertEqual(exact_pair(FAMILIES["causal"], 0x3EFFFFFE)["gap"], 2)

    def test_rounding_boundaries(self):
        self.assertEqual(rounded_word(F(1, 2**150)), 0)
        self.assertEqual(rounded_word(F(-1, 2**150)), 0x80000000)
        self.assertEqual(rounded_word(F(3, 2**150)), 2)
        self.assertEqual(rounded_word(F(3, 2) - F(1, 2**24)), 0x3FC00000)
        zero = exact_pair(FAMILIES["zero-feedback"], 0x80000000)
        self.assertEqual(zero["controllers"][0]["states"], [0x80000000, 0])

    def test_reject_real_cut(self):
        self.rejected(lambda r: r["families"][0]["cuts"][0][1].__setitem__("word", 0x3F000000))

    def test_reject_real_zero_correction(self):
        self.rejected(lambda r: r["families"][0]["intervals"][-1].__setitem__("support_flag", False))

    def test_reject_search_change(self):
        self.rejected(lambda r: r["families"][0]["cuts"][0][1]["search"][0].__setitem__("guard", 2))

    def test_reject_source_change(self):
        self.rejected(lambda r: r["families"][0]["probes"][0].__setitem__("source_word", 0))

    def test_reject_state_change(self):
        self.rejected(lambda r: r["families"][0]["probes"][0]["controllers"][0]["states"].__setitem__(1, 0))

    def test_reject_range_change(self):
        self.rejected(lambda r: r["families"][0]["intervals"][0].__setitem__("gap_range", [2, 2]))

    def test_reject_trajectory_change(self):
        self.rejected(lambda r: r["negative_control"][-1]["guards"].__setitem__(0, 0))

    def test_reject_missing_family(self):
        self.rejected(lambda r: r["families"].pop())

    def test_reject_missing_probe(self):
        self.rejected(lambda r: r["families"][0]["probes"].pop())


if __name__ == "__main__":
    unittest.main()
