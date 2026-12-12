"""Analytical anchors and corrupted actual-report rejection, hosted only."""

import copy
from fractions import Fraction as F
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_contextual_winograd import audit, rounded, word


class ContextualWinogradTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(Path("results/contextual-winograd/report.json").read_text())

    def rejected(self, change):
        corrupted = copy.deepcopy(self.report)
        change(corrupted)
        with self.assertRaises((AssertionError, ValueError)):
            audit(corrupted)

    def test_rounding_ties(self):
        self.assertEqual(rounded(F(1) + F(1, 2**24), 24), 1)
        self.assertEqual(rounded(F(1) + F(3, 2**24), 24), F(1) + F(1, 2**22))
        self.assertEqual(rounded(F(1) + F(1, 256), 8), 1)
        self.assertEqual(rounded(-F(1) - F(1, 256), 8), -1)
        self.assertEqual(word(F(1)), 0x3F800000)

    def test_complete_report_and_hand_witness(self):
        result = audit(self.report)
        main = next(item for item in result["all_cases"]["boundary"] if item["k"] == 12)
        self.assertEqual(main["fp32"]["last_codes_minus_plus"], [-63, -64])
        self.assertFalse(main["bf16"]["raw_pair_differs"])

    def test_missing_case(self):
        self.rejected(lambda report: report["rows"].pop())

    def test_hidden_source_sign_change(self):
        def change(report):
            report["rows"][0]["source_words"][8] ^= 0x8000
        self.rejected(change)

    def test_changed_scale(self):
        def change(report):
            report["rows"][0]["outputs"]["raw_fp32"]["scale_word"] = word(rounded(F(1, 254), 24))
        self.rejected(change)

    def test_transposed_output(self):
        def change(report):
            values = report["rows"][0]["outputs"]["raw_fp32"]["words"]
            values[:] = [values[4 * column + row] for row in range(4) for column in range(4)]
        self.rejected(change)

    def test_changed_payload(self):
        def change(report):
            payload = bytearray.fromhex(report["rows"][0]["payload_hex"])
            payload[0] ^= 1
            report["rows"][0]["payload_hex"] = payload.hex()
        self.rejected(change)


if __name__ == "__main__":
    unittest.main()
