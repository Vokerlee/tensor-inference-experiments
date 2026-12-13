"""Hosted controls for causal recovery, real feedback and adverse contracts."""

from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_shadow_controller_stream import audit, read_wire
from probe_shadow_controller_stream import run
from semantic_join_certificates import bf16, encode, observer_update
from shadow_controller_state import (BASE_BYTES, CONTRACT, HEADER, REGISTRY,
    ShadowController, decode_input, input_bytes, parse_snapshot)
from shadow_stream_arithmetic import (RECIPES, Recipe, four_chain_candidate,
    initial_input, maximum, ordered_reference, program, weighted_allowance, word16)


def advance(controller, source, recipe_id):
    recipe = RECIPES[recipe_id]
    candidate = four_chain_candidate(source, recipe)
    allowance, _ = weighted_allowance(source, recipe)
    return controller.process(recipe_id, source, candidate, allowance)


def prefix(controller):
    source = initial_input()
    records = []
    for recipe_id in program("probe")[:4]:
        result = advance(controller, source, recipe_id)
        source = result["reconstruction"].copy()
        records.append(result)
    return source, records


class ShadowStreamTests(unittest.TestCase):
    def test_native_rounding_difference_and_actual_bound(self):
        source = initial_input()
        h = ordered_reference(source, RECIPES[0])
        c = four_chain_candidate(source, RECIPES[0])
        self.assertTrue(np.all(h.view(np.uint32) == 0x40008000))
        self.assertTrue(np.all(c.view(np.uint32) == 0x40008001))
        radius, metadata = weighted_allowance(source, RECIPES[0])
        self.assertTrue(np.all((radius >= np.abs(h - c)) & (radius < 2**-12)))
        self.assertEqual((metadata["reference_depth"], metadata["candidate_depth"]), (129, 37))
        deferred = ShadowController("deferred")
        result = advance(deferred, source, 0)
        self.assertTrue(result["event"]["original"]["mode_certified"])
        self.assertFalse(result["event"]["original"]["complete_state_certified"])
        self.assertTrue(result["enclosure"]["data"][0])
        self.assertEqual((word16(deferred.low), word16(deferred.high)), (0x3FC0, 0x3FC1))
        self.assertEqual(deferred.queries, [])

    def test_biased_graph_and_rounding_depth(self):
        source = np.full((1, 128), 1.5, dtype=np.float32)
        for recipe_id, expected in ((2, 193 / 128), (4, 1)):
            recipe = RECIPES[recipe_id]
            h, c = ordered_reference(source, recipe), four_chain_candidate(source, recipe)
            self.assertTrue(np.all(h == expected) and np.array_equal(h, c))
            _, metadata = weighted_allowance(source, recipe)
            self.assertEqual((metadata["reference_depth"], metadata["candidate_depth"],
                              metadata["bias_allowance_additions"]), (130, 38, 1))
        with self.assertRaises(ValueError):
            four_chain_candidate(source, Recipe(2, "warm", 1 / 128, 0))

    def test_both_continuations_and_both_recovery_policies(self):
        for branch in ("probe", "coalescence"):
            for policy in ("eager", "deferred"):
                controller = ShadowController(policy)
                source, reference_source = initial_input(), initial_input()
                reference_state, reference_mode = np.float32(1), 0
                for recipe_id in program(branch):
                    h = ordered_reference(reference_source, RECIPES[recipe_id])
                    reference_state, reference_mode = observer_update(
                        maximum(h), state=reference_state, mode=int(reference_mode))
                    expected = encode(bf16(h), 4 if reference_mode == 0 else 8)
                    result = advance(controller, source, recipe_id)
                    self.assertTrue(np.array_equal(result["codes"], expected[0]))
                    self.assertTrue(np.array_equal(result["header"], expected[1]))
                    self.assertEqual(result["mode"], int(reference_mode))
                    self.assertTrue(controller.low <= reference_state <= controller.high)
                    parse_snapshot(controller.snapshot())
                    read_wire(controller.snapshot().hex())
                    source, reference_source = result["reconstruction"].copy(), expected[2].copy()
                triggers = [q["trigger_step"] for q in controller.queries]
                self.assertEqual(triggers, [1] if policy == "eager" else ([5] if branch == "probe" else []))
                self.assertTrue(all(q["source_step"] == 1 for q in controller.queries))

    def test_owned_source_survives_original_storage_overwrite(self):
        controller = ShadowController("deferred")
        source = initial_input()
        old_bytes = input_bytes(source)
        result = advance(controller, source, 0)
        source.fill(0)
        source = result["reconstruction"].copy()
        for recipe_id in (1, 2, 2, 3):
            source = advance(controller, source, recipe_id)["reconstruction"].copy()
        self.assertEqual(len(controller.queries), 1)
        self.assertEqual(controller.queries[0]["input_hex"], old_bytes.hex())
        self.assertEqual(controller.queries[0]["maximum_word"], 0x4000)

    def test_budget_boundary_forces_recovery_before_eviction(self):
        fitting, tight = ShadowController("deferred", budget=481), ShadowController("deferred", budget=480)
        _, fitting_events = prefix(fitting)
        _, tight_events = prefix(tight)
        self.assertEqual(len(fitting.snapshot()), 481)
        self.assertEqual(fitting_events[-1]["event"]["recovery"], None)
        self.assertEqual(tight_events[-1]["event"]["recovery"], "budget")
        self.assertEqual([(q["source_step"], q["trigger_step"]) for q in tight.queries], [(1, 4)])
        self.assertLessEqual(len(tight.snapshot()), 480)
        minimum = ShadowController("deferred", budget=BASE_BYTES)
        result = advance(minimum, initial_input(), 0)
        self.assertEqual(result["event"]["recovery"], "budget")
        self.assertEqual(len(minimum.snapshot()), BASE_BYTES)
        with self.assertRaises(ValueError):
            ShadowController("deferred", budget=BASE_BYTES - 1)

    def test_current_exact_observation_does_not_repair_old_state(self):
        controller = ShadowController("deferred")
        source, _ = prefix(controller)
        candidate = four_chain_candidate(source, RECIPES[3])
        reference = ordered_reference(source, RECIPES[3])
        self.assertTrue(np.array_equal(candidate, reference))
        wrong, wrong_mode = observer_update(maximum(reference), state=controller.state, mode=controller.mode)
        self.assertEqual((word16(wrong), int(wrong_mode)), (0x4000, 1))
        result = advance(controller, source, 3)
        self.assertEqual((word16(result["state"]), result["mode"]), (0x3FFF, 0))
        self.assertEqual(controller.counters["causal_replay_updates"], 4)

    def test_receipt_corruption_registry_and_causal_order(self):
        controller = ShadowController("deferred")
        prefix(controller)
        original = controller.snapshot()
        cases = []
        for offset in (0, HEADER.size, BASE_BYTES + 9):
            changed = bytearray(original)
            changed[offset] ^= 1
            cases.append(bytes(changed))
        # A rehashed reordered packet still fails causal validation.
        changed = bytearray(original)
        struct.pack_into("<I", changed, BASE_BYTES + 1, 2)
        packet_end = BASE_BYTES + 296
        changed[packet_end - 32:packet_end] = sha256(changed[BASE_BYTES:packet_end - 32]).digest()
        cases.extend((bytes(changed), original[:-1]))
        for changed in cases:
            with self.subTest(case=sha256(changed).hexdigest()):
                with self.assertRaises(ValueError):
                    parse_snapshot(changed)
                with self.assertRaises(ValueError):
                    read_wire(changed.hex())

    def test_empty_history_requires_exact_matching_checkpoint(self):
        controller = ShadowController("deferred")
        controller.state = controller.high = np.float32(1.5)
        with self.assertRaises(ValueError):
            parse_snapshot(controller.snapshot())
        with self.assertRaises(ValueError):
            read_wire(controller.snapshot().hex())

    def test_unmodeled_effect_contracts_rejected(self):
        for field, value in (("observer", "fp32"), ("scale_source", "smoothed-state"),
                             ("raw_fanout", True), ("producer_mode_dependent", True),
                             ("score_source", "hidden-switches"), ("rounding", "stochastic")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                ShadowController("deferred", contract=dict(CONTRACT, **{field: value}))

    def test_bad_domains_and_stale_interval_rejected(self):
        source = initial_input()
        source[0, 0] = np.float32(2**-133)
        with self.assertRaises(ValueError):
            four_chain_candidate(source, RECIPES[1])
        source.fill(np.float32(2**127))
        with np.errstate(over="ignore"), self.assertRaises(ValueError):
            ordered_reference(source, RECIPES[0])
        with self.assertRaises(ValueError):
            decode_input(b"short")
        bad = initial_input()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            input_bytes(bad)
        controller = ShadowController("deferred")
        controller.low, controller.high = np.float32(2), np.float32(1)
        with self.assertRaises(ValueError):
            advance(controller, initial_input(), 0)

    def test_data_fallback_computes_current_reference_once(self):
        controller = ShadowController("deferred")
        source = initial_input()
        candidate = four_chain_candidate(source, RECIPES[0])
        result = controller.process(0, source, candidate, np.ones_like(candidate))
        self.assertTrue(result["event"]["reference_data_used"])
        self.assertTrue(np.array_equal(result["raw"], ordered_reference(source, RECIPES[0])))
        self.assertEqual(len(controller.queries), 1)
        self.assertEqual((controller.queries[0]["source_step"], controller.queries[0]["trigger_step"]), (1, 1))

    def test_full_evidence_and_independent_corruption_rejections(self):
        (ROOT / "results").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "results") as name, redirect_stdout(io.StringIO()):
            output = Path(name) / "fixture"
            run(output)
            audit(output)
            original = json.loads((output / "report.json").read_text())
            changes = []
            changed = deepcopy(original)
            changed["runs"][5]["simulator"]["reference_calls"] += 1
            changes.append(changed)
            changed = deepcopy(original)
            changed["score"]["modeled_hardware_energy"] = True
            changes.append(changed)
            changed = deepcopy(original)
            changed["provenance"]["source_sha256"].pop("shadow_controller_state.py")
            changes.append(changed)
            changed = deepcopy(original)
            changed["recipes"][2]["bias_word"] = 0
            changes.append(changed)
            for changed in changes:
                (output / "report.json").write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    audit(output)
            (output / "report.json").write_text(json.dumps(original))
            events = json.loads((output / "events.json").read_text())
            events["probe"]["C-deferred"]["queries"][0]["source_step"] = 5
            (output / "events.json").write_text(json.dumps(events))
            data = (output / "events.json").read_bytes()
            original["retained_files"]["events.json"] = dict(bytes=len(data), sha256=sha256(data).hexdigest())
            (output / "report.json").write_text(json.dumps(original))
            with self.assertRaises(ValueError):
                audit(output)


if __name__ == "__main__":
    unittest.main()
