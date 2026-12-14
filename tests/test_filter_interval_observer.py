"""Boundary, refusal and independent-certificate contracts; hosted CPU only."""

from copy import deepcopy
import unittest

from audit_filter_interval_observer import certificate, full_graph
from filter_interval_observer import ConstructionLimit, IntervalObserverBuilder, QueryBudget
from probe_filter_interval_observer import complete_graph


class IntervalObserverContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.builder = IntervalObserverBuilder(3, 6, ["0", "1/4", "1"])
        cls.record = dict(name="small", precision=3, bias=6, alphabet=["0", "1/4", "1"],
                          **cls.builder.construct())
        cls.rows = []
        complete_graph(cls.builder, cls.record, cls.rows)

    def test_complete_native_graph_matches_the_interval_certificate(self):
        result = certificate(self.record)
        graph = full_graph(self.record, self.rows)
        self.assertEqual(graph["states"], 32)
        self.assertEqual(len(set(graph["partition"])), result["proper_minimum"])

    def test_non_native_input_and_invalid_range_are_refused(self):
        with self.assertRaisesRegex(ValueError, "native"):
            IntervalObserverBuilder(3, 6, ["0", "1/3", "1"])
        with self.assertRaisesRegex(ValueError, "normal-range"):
            IntervalObserverBuilder(8, 9, ["0", "1"])

    def test_query_limit_preserves_partial_state_without_certifying_an_upper(self):
        builder = IntervalObserverBuilder(3, 6, ["0", "1"], query_limit=1)
        with self.assertRaises(ConstructionLimit):
            builder.construct()
        partial = builder.partial("Native transition query cap reached")
        self.assertEqual(partial["queries"], 1)
        self.assertTrue(partial["pending"])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            certificate(partial)

    def test_cell_limit_does_not_invent_a_stable_quotient(self):
        builder = IntervalObserverBuilder(3, 6, ["0", "1/4", "1"], cell_limit=2)
        with self.assertRaisesRegex(ConstructionLimit, "cell cap"):
            builder.construct()
        self.assertEqual(sum(map(len, builder.partial("cap")["cuts"])), 2)

    def test_total_query_budget_is_shared_by_distinct_builders(self):
        budget = QueryBudget(limit=2)
        first = IntervalObserverBuilder(3, 6, ["0", "1"], budget=budget)
        second = IntervalObserverBuilder(4, 7, ["0", "1"], budget=budget)
        first.step(0, 0, 0)
        second.step(0, 0, 1)
        with self.assertRaises(ConstructionLimit):
            second.step(0, 0, 0)
        self.assertEqual((first.queries, second.queries, budget.used), (1, 1, 2))

    def test_a_distinguishing_path_cannot_be_substituted_after_synthesis(self):
        bad = deepcopy(self.record)
        bad["boundary_words"][0]["left_path"][-1][1] ^= 1
        with self.assertRaisesRegex(ValueError, "Native path"):
            certificate(bad)


if __name__ == "__main__":
    unittest.main()
