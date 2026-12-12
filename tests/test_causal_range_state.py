"""Grouped exactness, source release, unsupported menus and evidence corruption."""

import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_causal_range_state import verify_record
from causal_range_state import Layout, Stream, steps
from dyadic_continuation import Carrier, query, recode
from probe_causal_range_state import trace


CASE = dict(name="owner-ties", words=[0x3FA0, 0x42FE, 0x437E, 0x43FE, 0x447E],
            groups=[[0, 1, 3], [0, 2, 4]], order=list(range(5)), capacity=32)


class CausalRangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads(json.dumps(trace(CASE)))

    def test_exact_owner_transfer_and_complete_event_replay(self):
        result = verify_record(self.record, CASE)
        self.assertGreater(result["owner"], 0)
        self.assertGreater(result["recode"], 0)

    def test_header_boundaries_and_int4_only_change(self):
        self.assertEqual(steps(0), (None, None))
        self.assertEqual(steps(1), (-139, -135))
        self.assertEqual(steps(0x7F7F), (122, 126))
        self.assertEqual(steps(0x42E0), (0, 4))
        self.assertEqual(steps(0x42E2), (0, 5))

    def test_sources_and_step_labels_are_not_retained(self):
        stream = Stream(Layout(5, CASE["groups"], CASE["order"]))
        for word in CASE["words"]:
            stream.arrive(word)
        self.assertEqual(set(Stream.__slots__), {
            "layout", "indexed", "position", "headers", "states", "masks",
            "next", "heads", "operations"})
        self.assertFalse(hasattr(stream, "words"))
        self.assertFalse(hasattr(stream, "exponents"))

    def test_invalid_families_sources_and_arrivals_are_rejected(self):
        for groups, order, capacity in (([[0]], [0, 1], 32),
                                        ([[0, 1], [0, 1]], [0, 1], 32),
                                        ([[1, 0]], [0, 1], 32),
                                        ([[0, 1]], [False, True], 32),
                                        ([[0, 1]], [0, 1], 33)):
            with self.assertRaises(ValueError):
                Layout(2, groups, order, capacity)
        for word in (True, -1, 65536, 0x7F80, 0x7FFF, 0xFF80):
            with self.assertRaises(ValueError):
                Stream(Layout(1, [[0]], [0])).arrive(word)
        stream = Stream(Layout(1, [[0]], [0]))
        with self.assertRaises(ValueError):
            stream.consume()
        stream.arrive(0)
        with self.assertRaises(ValueError):
            stream.arrive(0)

    def test_finer_new_version_new_group_and_mutable_windows_are_not_silent(self):
        stream = Stream(Layout(1, [[0]], [0]))
        stream.arrive(0x3F80)
        with self.assertRaises(ValueError):
            stream.consume(version=1)
        with self.assertRaises(TypeError):
            stream.consume(groups=[[0]])
        with self.assertRaises(TypeError):
            stream.arrive(0, remove=0)
        with self.assertRaises(ValueError):
            query(Carrier(1, 1), -1)
        with self.assertRaises(TypeError):
            recode(Carrier(1, 1), 1, limit=1)

    def test_source_header_state_owner_and_cost_corruption_are_rejected(self):
        mutations = (
            lambda r: r["case"]["words"].__setitem__(0, 0),
            lambda r: r["stages"][0][2]["headers"][0].__setitem__(0, 122),
            lambda r: r["stages"][-1][2]["states"][0].__setitem__(0, 127),
            lambda r: r["stages"][-1][2]["heads"].__setitem__(0, 123),
            lambda r: r["stages"][-1][2]["next"].__setitem__(0, 123),
            lambda r: r["counts"].__setitem__("mr", r["counts"]["mr"] + 1),
            lambda r: r["inventory"].__setitem__("indexed_arrays", 0),
            lambda r: r["raw_outputs"][0][0].__setitem__(0, 126),
            lambda r: r["baseline_inventory"].__setitem__("raw_source_writes", 0),
            lambda r: r["stages"][0][2]["operations"].pop(),
        )
        for mutation in mutations:
            changed = copy.deepcopy(self.record)
            mutation(changed)
            with self.assertRaises(ValueError):
                verify_record(changed, CASE)

    def test_truncated_reordered_or_extra_stages_are_rejected(self):
        for modification in (lambda stages: stages[:-1],
                             lambda stages: list(reversed(stages)),
                             lambda stages: stages + stages[-1:]):
            changed = copy.deepcopy(self.record)
            changed["stages"] = modification(changed["stages"])
            with self.assertRaises(ValueError):
                verify_record(changed, CASE)


if __name__ == "__main__":
    unittest.main()
