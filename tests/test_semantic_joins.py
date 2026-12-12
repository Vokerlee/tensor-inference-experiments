"""Adverse semantic contracts, native trees and independent corruption checks."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_semantic_joins import INPUT, check_gate, load, source_operands
from native_join_arithmetic import matrix_pair, source_bounds, upper_add, upper_product
from semantic_join_certificates import bf16, certify, encode, observer_update, pot_headers
import semantic_join_oracle as oracle


def panel(value):
    return np.full((1, 128), value, dtype=np.float32)


class SemanticJoinTests(unittest.TestCase):
    def test_fp32_ema_coalesces_without_mode_recovery(self):
        left = panel(0)
        left[0, [0, 1, 5]] = [1, 2**-24, -2**-24]
        h, c, _ = matrix_pair(left, np.ones((128, 1), dtype=np.float32))
        self.assertEqual((int(h.view(np.uint32)[0, 0]), int(c.view(np.uint32)[0, 0])),
                         (0x3F7FFFFF, 0x3F800000))
        states = np.array([h[0, 0], c[0, 0]], dtype=np.float32)
        modes = (states >= 1).astype(np.uint8)
        updated = np.add(np.multiply(states, np.float32(0.5), dtype=np.float32),
                         np.float32(0.375), dtype=np.float32)
        self.assertEqual(updated.view(np.uint32).tolist(), [0x3F600000, 0x3F600000])
        next_modes = np.where(updated >= 1, 1, np.where(updated <= 0.5, 0, modes))
        self.assertEqual(next_modes.tolist(), [0, 1])
        self.assertEqual(oracle.add(oracle.rounded(oracle.units(0x3F7FFFFF), -150),
                                    int(np.float32(0.375).view(np.uint32))), 0x3F600000)

    def test_native_four_chain_midpoint(self):
        left = panel(0)
        left[0, [0, 1, 3, 5]] = [2, 2**-23, -2**-8, -2**-23]
        right = np.ones((128, 1), dtype=np.float32)
        h, c, metadata = matrix_pair(left, right)
        self.assertEqual(int(h.view(np.uint32)[0, 0]), 0x3FFF7FFF)
        self.assertEqual(int(c.view(np.uint32)[0, 0]), 0x3FFF8000)
        expected = oracle.native_dot(left.view(np.uint32)[0].tolist(), right.view(np.uint32)[:, 0].tolist())
        self.assertEqual(expected[:2], (0x3FFF7FFF, 0x3FFF8000))
        self.assertEqual((metadata["reference_depth"], metadata["candidate_depth"]), (129, 37))

    def test_padded_reduction_depths_and_source_bounds(self):
        left = np.pad(np.ones((1, 288), dtype=np.float32), [(0, 0), (0, 96)])
        right = np.pad(np.ones((288, 128), dtype=np.float32), [(0, 96), (0, 0)])
        h, c, counts = matrix_pair(left, right)
        self.assertTrue(np.all(h == 288) and np.array_equal(h, c))
        self.assertEqual((counts["reference_depth"], counts["candidate_depth"]), (131, 39))
        self.assertEqual(counts["reference_additions"], 128 * 387)
        self.assertEqual(counts["candidate_additions"], 128 * 399)
        bounds = source_bounds(left, right)
        for name in ("weighted", "cauchy", "combined", "diagnostic"):
            self.assertTrue(np.all(bounds[name] >= np.abs(h - c)))
        self.assertEqual(bounds["beta"].shape, (1, 384))

    def test_product_domain_and_overflow_rejected(self):
        left, right = panel(0), np.ones((128, 1), dtype=np.float32)
        left[0, 0] = np.float32(2**-133)
        right[0, 0] = np.float32(2**-133)
        with self.assertRaises(ValueError):
            matrix_pair(left, right)
        left[0, :2] = np.float32(2**127)
        right[:2, 0] = 1
        with np.errstate(over="ignore"), self.assertRaises(ValueError):
            matrix_pair(left, right)

    def test_lost_positive_addend_is_rounded_up(self):
        result = upper_add(np.float32(1), np.float32(2**-100))
        self.assertEqual(int(result.view(np.uint32)), 0x3F800001)
        self.assertEqual(oracle.upper_add(0x3F800000, int(np.float32(2**-100).view(np.uint32))), 0x3F800001)
        with self.assertRaises(ValueError):
            upper_product(np.float32(0), np.float32(np.inf))
        with self.assertRaises(ValueError):
            upper_product(np.float32(-1), np.float32(-1))

    def test_data_equal_does_not_preserve_control(self):
        low, high = panel(2), panel(2 + 2**-6)
        for bits in (4, 8):
            self.assertTrue(np.array_equal(encode(low, bits)[0], encode(high, bits)[0]))
            arrays = certify((low + high) / np.float32(2), panel(2**-7), bits)
            self.assertTrue(arrays["data"][0] and arrays["mode_only"][0])
            self.assertFalse(arrays["complete_update"][0] or arrays["joint"][0])

    def test_same_maximum_and_int8_code_do_not_preserve_int4(self):
        centre, radius = panel(0), panel(0)
        centre[0, 0] = 127
        centre[0, 1], radius[0, 1] = 16.0625, 0.0625
        four, eight = certify(centre, radius, 4), certify(centre, radius, 8)
        self.assertTrue(four["exact_max"][0] and four["complete_update"][0])
        self.assertFalse(four["data"][0] or four["joint"][0])
        self.assertTrue(eight["data"][0] and eight["joint"][0])

    def test_complete_update_can_match_without_exact_maximum(self):
        arrays = certify(panel(2 - 2**-8), panel(2**-8), 8)
        self.assertFalse(arrays["exact_max"][0] or arrays["raw_box"][0])
        self.assertTrue(arrays["complete_update"][0] and arrays["joint"][0])
        self.assertEqual(float(arrays["state_lower"][0]), 1.5)

    def test_coalesced_statistic_does_not_reset_hysteresis(self):
        h, mh = observer_update(np.float32(1.5), state=2, mode=1, lower=1, upper=2)
        l, ml = observer_update(np.float32(1.5), state=255 / 128, mode=0, lower=1, upper=2)
        self.assertEqual(float(h), 1.75)
        self.assertEqual(float(l), 1.75)
        self.assertEqual((int(mh), int(ml)), (1, 0))

    def test_rounded_ema_has_multiple_fixed_states(self):
        z = np.float32(1 + 2**-7)
        for state in (1, 1 + 2**-7, 1 + 2**-6):
            updated, _ = observer_update(z, state=state)
            self.assertEqual(float(updated), state)

    def test_zero_header_and_signed_zero(self):
        values = panel(-0.0)
        for bits in (4, 8):
            codes, header, reconstructed = encode(values, bits)
            self.assertEqual(int(header[0]), -32768)
            self.assertFalse(codes.any() or reconstructed.view(np.uint32).any())
            self.assertTrue(certify(values, panel(0), bits)["joint"][0])
        self.assertEqual(bf16(np.float32(1)).shape, ())

    def test_header_boundary_and_negative_ties(self):
        centre, error = panel(7 + 2**-6), panel(2**-6)
        arrays = certify(centre, error, 4)
        self.assertFalse(arrays["header"][0] or arrays["data"][0])
        self.assertEqual(oracle.code(int(np.float32(-16).view(np.uint32)), 5, 4), 0)
        self.assertEqual(oracle.code(int(np.float32(-16.125).view(np.uint32)), 5, 4), -1)

    def test_independent_gate_oracle_and_corruptions(self):
        centre, error = panel(2), panel(0)
        arrays = certify(centre, error, 4)
        counts = check_gate(centre.view(np.uint32), error.view(np.uint32), arrays, 4)
        self.assertEqual(counts["joint"], 1)
        for name, value in (("joint", False), ("mode_upper", 1), ("state_upper", 0),
                            ("code_upper", 0), ("header_upper", 0), ("lower", 3)):
            corrupt = deepcopy(arrays)
            corrupt[name].flat[0] = value
            with self.subTest(field=name), self.assertRaises(ValueError):
                check_gate(centre.view(np.uint32), error.view(np.uint32), corrupt, 4)

    def test_changed_evidence_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            path = directory / "one.npz"
            np.savez_compressed(path, value=np.array([1], dtype=np.float32))
            metadata = dict(arrays=path.name, bytes=path.stat().st_size,
                            sha256=sha256(path.read_bytes()).hexdigest())
            self.assertEqual(float(load(directory, metadata)["value"][0]), 1)
            metadata["sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                load(directory, metadata)

    def test_changed_original_source_hash_is_rejected_before_decode(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            path = directory / INPUT
            path.parent.mkdir(parents=True)
            path.write_bytes(b"not the pinned source archive")
            with patch("audit_semantic_joins.ROOT", directory), self.assertRaises(ValueError):
                source_operands(directory)

    def test_invalid_boundary_contracts(self):
        with self.assertRaises(ValueError):
            certify(panel(1), panel(-1), 4)
        with self.assertRaises(ValueError):
            certify(panel(1), panel(0), 6)
        with self.assertRaises(ValueError):
            pot_headers(np.array([np.inf], dtype=np.float32), 4)
        with self.assertRaises(ValueError):
            encode(panel(1 + 2**-20), 8)


if __name__ == "__main__":
    unittest.main()
