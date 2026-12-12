"""Reject meaningful changes to independently replayed scientific evidence."""

from copy import deepcopy
from fractions import Fraction as F
import json
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_source_observer_floor import audit, bf16_value, nearest_bf16


class SourceObserverFloorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((ROOT / "results/source-observer-floor/report.json").read_text())

    def rejected(self, change):
        report = deepcopy(self.report)
        change(report)
        with self.assertRaises((AssertionError, ValueError)):
            audit(report)

    def test_exact_anchors(self):
        summary = audit(self.report)
        self.assertEqual((summary["receivers"], summary["outcomes"], summary["codec_controls"]), (7, 14, 44))
        self.assertEqual(summary["inapplicable_floor_outcomes"], 2)
        selector = self.report["receivers"][1]
        self.assertEqual(selector["descriptor"]["centered_energy"], [8, 3])
        for outcome in selector["outcomes"]:
            self.assertEqual(F(*outcome["half_gap_squared"]), F(1, 2**30))
        self.assertEqual(bf16_value(1), F(1, 2**133))
        # Direct rounding above a BF16 tie must not double-round via FP32.
        self.assertEqual(nearest_bf16("3ff0100000400000", "gradual"), 0x3F81)

    def test_changed_source(self):
        self.rejected(lambda r: r["receivers"][1]["outcomes"][0]["source_a"].__setitem__(0, 1))

    def test_changed_descriptor(self):
        self.rejected(lambda r: r["receivers"][1]["descriptor"].__setitem__("centered_energy", [9, 3]))

    def test_false_rank_applicability(self):
        self.rejected(lambda r: r["receivers"][4]["descriptor"].__setitem__("rank_upper", 2))

    def test_changed_codec(self):
        self.rejected(lambda r: r["codec_controls"][0].__setitem__("bf16_word", 1))

    def test_broken_permutation(self):
        self.rejected(lambda r: r["receivers"][6]["permutation"].__setitem__(0, 0))

    def test_forged_floor_result(self):
        self.rejected(lambda r: r["receivers"][1]["outcomes"][0].__setitem__("floor_realized", False))

    def test_changed_energy(self):
        self.rejected(lambda r: r["receivers"][1]["outcomes"][0]["energies"].__setitem__(0, [123, 1]))

    def test_missing_control(self):
        self.rejected(lambda r: r["receivers"].pop(4))


if __name__ == "__main__":
    unittest.main()
