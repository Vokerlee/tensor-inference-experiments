"""Hosted adverse tests for paid source relations and native rejoining."""

from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_relational_rejoin import audit
from native_join_arithmetic import matrix_pair, upper_product
from probe_relational_rejoin import ReferenceBox, encoded_endpoints, initial, run
from relational_rejoin_arithmetic import (RECIPES, SIGMA, candidate, ordered,
    output_enclosures, prepare, source_enclosure, weights)


class RelationalRejoinTests(unittest.TestCase):
    def test_signed_weight_transport_and_unequal_native_inputs(self):
        source = np.ones((1, 128), dtype=np.float32)
        low, high = source / np.float32(2), source + np.float32(0.5)
        matrix = np.full((128, 128), 1 / 128, dtype=np.float32)
        matrix[::2, :64] *= -1
        matrix[1::2, 64:] *= -1
        descriptor = prepare(matrix, 0)
        bounds = source_enclosure(source, low, high, descriptor)
        raw = candidate(source, matrix)
        lower, upper, _, _ = output_enclosures(raw, bounds)
        for column in (0, 64):
            for greatest in (False, True):
                choose_high = matrix[:, column] >= 0
                if not greatest:
                    choose_high = ~choose_high
                actual = np.where(choose_high[None, :], high, low)
                reference = ordered(actual, matrix)
                self.assertTrue(np.all(lower <= reference) and np.all(reference <= upper))
        self.assertGreater(float(bounds["positive"]), 0)
        self.assertGreater(float(bounds["negative"]), 0)

    def test_gradual_underflow_needs_an_absolute_term(self):
        source = np.full((1, 128), 2**-75, dtype=np.float32)
        matrix = np.full((128, 128), 2**-75, dtype=np.float32)
        bounds = source_enclosure(source, source, source, prepare(matrix, 0))
        self.assertFalse(ordered(source, matrix).any() or candidate(source, matrix).any())
        exact_dot = np.float32(64) * SIGMA
        relative_only = upper_product(bounds["gamma_h"], bounds["source_sum"])
        self.assertLess(float(relative_only), float(exact_dot))
        self.assertGreaterEqual(float(bounds["round_h"]), float(exact_dot))
        self.assertGreater(int(np.asarray(bounds["underflow_h"]).view(np.uint32)), 0)
        with self.assertRaises(ValueError):
            matrix_pair(source, matrix)

    def test_overflow_is_rejected_without_reference_execution(self):
        source = np.full((1, 128), 2**120, dtype=np.float32)
        matrix = np.full((128, 128), 1, dtype=np.float32)
        with patch("relational_rejoin_arithmetic.ordered", side_effect=AssertionError("forbidden H")):
            with self.assertRaises(ValueError):
                source_enclosure(source, source, source, prepare(matrix, 0))

    def test_candidate_does_not_compute_reference(self):
        with patch("relational_rejoin_arithmetic.ordered", side_effect=AssertionError("forbidden H")):
            result = candidate(initial(), weights(RECIPES[0]))
        self.assertTrue(np.all(result.view(np.uint32) == 0x40008001))

    def test_ftz_and_invalid_input_contracts_rejected(self):
        source = initial()
        descriptor = prepare(weights(RECIPES[0]), 0)
        with self.assertRaises(ValueError):
            source_enclosure(source, source, source, descriptor, contract="FTZ")
        with self.assertRaises(ValueError):
            source_enclosure(source, source + 1, source, descriptor)
        with self.assertRaises(ValueError):
            source_enclosure(source, source, source, prepare(weights(RECIPES[0]), 1.5))
        broken = source.copy()
        broken[0, 0] = np.inf
        with self.assertRaises(ValueError):
            source_enclosure(broken, source, source, descriptor)

    def test_directed_rejoin_and_strong_identical_graph_baseline(self):
        source = np.full((1, 128), 2.25, dtype=np.float32)
        low = np.full_like(source, 2)
        matrix = weights(RECIPES[5])
        bounds = source_enclosure(source, low, source, prepare(matrix, 1.5), biased=True)
        raw = candidate(source, matrix, 1.5)
        lower, upper, sym_low, sym_high = output_enclosures(raw, bounds)
        from semantic_join_certificates import bf16
        directed = encoded_endpoints(bf16(lower), bf16(upper))[1]
        symmetric = encoded_endpoints(bf16(sym_low), bf16(sym_high))[1]
        self.assertTrue(np.array_equal(directed["code_low"], directed["code_high"]))
        self.assertFalse(np.array_equal(symmetric["code_low"], symmetric["code_high"]))
        self.assertEqual(int(directed["code_low"][0, 0]), 100)
        # A same-input/same-graph identity is stronger than a generic roundoff
        # envelope: this bound deliberately does not claim optimality there.
        same = ordered(source, matrix, 1.5)
        self.assertTrue(np.array_equal(same, ordered(source.copy(), matrix.copy(), 1.5)))
        self.assertGreater(float(bounds["round_total"]), 0)

    def test_header_uncertainty_is_not_hidden(self):
        with self.assertRaises(ValueError):
            encoded_endpoints(np.full((1, 128), 7, dtype=np.float32),
                              np.full((1, 128), 8, dtype=np.float32))

    def test_complete_replay_and_evidence_corruptions(self):
        (ROOT / "results").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "results") as name, redirect_stdout(io.StringIO()):
            output = Path(name) / "fixture"
            run(output)
            audit(output)
            original = json.loads((output / "report.json").read_text())
            for mutate in (lambda r: r["runs"][0].update(code_payload_bits=5120),
                           lambda r: r["contract"].update(raw_fanout=True),
                           lambda r: r["contract"].update(mode_dependent_weights=True),
                           lambda r: r["software"].update(active_reference_calls=1)):
                changed = deepcopy(original)
                mutate(changed)
                (output / "report.json").write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    audit(output)
            (output / "report.json").write_text(json.dumps(original))
            with np.load(output / "traces.npz", allow_pickle=False) as archive:
                original_arrays = {k: archive[k] for k in archive.files}
            for field in ("bound_underflow_h", "bound_gamma_h", "active_input_low", "active_low_max"):
                arrays = deepcopy(original_arrays)
                arrays[field].flat[-1] = 0
                np.savez_compressed(output / "traces.npz", **arrays)
                payload = (output / "traces.npz").read_bytes()
                report = deepcopy(original)
                report["arrays"].update(bytes=len(payload), sha256=sha256(payload).hexdigest())
                (output / "report.json").write_text(json.dumps(report))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    audit(output)

    def test_active_analysis_finishes_before_any_truth_reference_call(self):
        (ROOT / "results").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "results") as name:
            output = Path(name) / "fixture"
            with patch("probe_relational_rejoin.ordered", side_effect=RuntimeError("H disabled")):
                with self.assertRaises(RuntimeError):
                    run(output)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["completed_active"], list(range(7)))
            self.assertEqual(report["completed_truth"], [])
            self.assertEqual(report["software"]["active_reference_calls"], 0)


if __name__ == "__main__":
    unittest.main()
