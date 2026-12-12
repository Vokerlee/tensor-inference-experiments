"""Boundary and corruption controls for the observation-only reference target."""

from pathlib import Path
import struct
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_observation_contract import audit_panel, bf16_word, units
from bf16_observation_contract import bf16_words, panel_observations


def word(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def fixture(candidate, error, reference=None):
    c = np.array([candidate], dtype=np.float32)
    e = np.array([error], dtype=np.float32)
    r = np.array([reference if reference is not None else candidate], dtype=np.float32)
    accepted = np.zeros_like(c, dtype=np.bool_)
    output = panel_observations(c, e, r, accepted)
    record = {key: value.view(np.uint32)[0, 0].item() if value.dtype == np.float32
              else value[0, 0].item() for key, value in output.items()}
    repaired = ((r.view(np.uint32) + 0x7FFF + ((r.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16)
    inputs = [value[0].tolist() for value in (c.view(np.uint32), e.view(np.uint32),
              r.view(np.uint32), accepted, repaired)]
    return inputs, record


class ObservationContractTests(unittest.TestCase):
    def test_exact_ieee_units(self):
        self.assertEqual(units(word(1)), 1 << 149)
        self.assertEqual(units(1), 1)
        self.assertEqual(units(0x80000001), -1)
        self.assertEqual(units(0x80000000), 0)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            units(0x7F800000)

    def test_even_ties_and_subnormal_rounding(self):
        self.assertEqual(bf16_word(units(word(1 + 2**-8))), 0x3F80)
        self.assertEqual(bf16_word(units(word(1 + 3 * 2**-8))), 0x3F82)
        self.assertEqual(bf16_word(1 << 15), 0)
        self.assertEqual(bf16_word(3 << 15), 2)
        self.assertEqual(bf16_word(-(1 << 149)), 0xBF80)

    def test_amax_can_be_known_without_all_outputs(self):
        inputs, record = fixture([2, 0.5 + 2**-9], [0, 2**-20])
        result = audit_panel(*inputs, record)
        self.assertTrue(record["certified"])
        self.assertFalse(record["box_all"])
        self.assertEqual(result["certified_without_box"], 1)

    def test_uniform_radius_can_lose_a_valid_amax_certificate(self):
        inputs, record = fixture([2, 0.5], [0, 1])
        audit_panel(*inputs, record)
        self.assertTrue(record["certified"])
        self.assertFalse(record["uniform_certified"])

    def test_conservative_arithmetic_loss_is_visible(self):
        inputs, record = fixture([1 + 2**-8], [0])
        result = audit_panel(*inputs, record)
        self.assertFalse(record["certified"])
        self.assertEqual(result["exact_amax_certified"], 1)

    def test_signed_zero_and_negative_input(self):
        inputs, record = fixture([-2, -0.0], [0, 0])
        audit_panel(*inputs, record)
        self.assertEqual(record["reference_word"], 0x4000)
        self.assertEqual(bf16_words(np.array([-0.0], dtype=np.float32))[0], 0)

    def test_inward_endpoint_is_rejected(self):
        inputs, record = fixture([2], [0.25])
        record["lower"] = word(2)
        with self.assertRaisesRegex(ValueError, "inward"):
            audit_panel(*inputs, record)

    def test_false_flag_and_false_reference_are_rejected(self):
        inputs, record = fixture([2], [0])
        record["certified"] = False
        with self.assertRaisesRegex(ValueError, "flag"):
            audit_panel(*inputs, record)
        inputs, record = fixture([2], [0], [3])
        with self.assertRaisesRegex(ValueError, "violates bound"):
            audit_panel(*inputs, record)

    def test_repaired_word_corruption_is_rejected(self):
        inputs, record = fixture([2], [0])
        inputs[-1][0] ^= 1
        with self.assertRaisesRegex(ValueError, "bitwise"):
            audit_panel(*inputs, record)

    def test_tail_is_kept_as_a_real_panel(self):
        c = np.ones((2, 129), dtype=np.float32)
        e = np.zeros_like(c)
        result = panel_observations(c, e, c, e.astype(np.bool_))
        self.assertEqual(result["certified"].shape, (2, 2))
        self.assertTrue(result["certified"].all())

    def test_invalid_domains(self):
        for candidate, error in (([np.nan], [0]), ([1], [-1]), ([np.inf], [0])):
            with self.assertRaises(ValueError):
                fixture(candidate, error)


if __name__ == "__main__":
    unittest.main()
