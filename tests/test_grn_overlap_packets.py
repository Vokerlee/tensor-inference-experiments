"""Coding and capacity boundaries independent of the stored captures."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from grn_overlap_packets import FREE, RAW, SECTOR, code, pressure, reconstruct


class TestPackets(unittest.TestCase):
    def test_signed_extremes_and_escapes(self):
        rows = np.zeros((12, 128), np.int8)
        rows[:2] = np.arange(-128, 128, dtype=np.int16).reshape(2, 128)
        for bits in range(1, 8):
            rows[bits + 1] = (np.arange(128) % (1 << bits)) - (1 << (bits - 1))
            rows[bits + 1, 7] = -127
        exponents = np.arange(-6, 6, dtype=np.int8)[:, None]
        _, _, sizes, modes, _ = reconstruct(rows, exponents)
        self.assertEqual(sizes[-1], 18)
        self.assertEqual(max(sizes), RAW)
        self.assertGreater(modes[8], 0)

    def test_rounding(self):
        x = np.zeros((1, 128), np.float32)
        x[0, :4] = [-127, 0.5, 1.5, 2.5]
        q, e = code(x)
        self.assertEqual(e.item(), 0)
        self.assertEqual(q[0, :4].tolist(), [-127, 0, 2, 2])

    def test_sector_rounding(self):
        for delta, sectors in [(-2, 0), (0, 0), (2, 1), (SECTOR + 2, 2)]:
            widths = np.array([FREE + delta] + [RAW] * 128)
            self.assertEqual(pressure(widths)["sectors"], sectors)
