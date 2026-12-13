"""Sharp controls for the frozen numerical resource-observation model."""

from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quantized_resource_topology import (
    LEVELS, bipartite, comparison_upper, cut, decision, graph_edges, laminar,
    minimal_uncertain, splice,
)


class ResourceTopologyTests(unittest.TestCase):
    def test_old_shared_three_state_table(self):
        flags = [(decision((F(1, 2), z))["failure"], decision((z, F(64)))["failure"]) for z in LEVELS]
        self.assertEqual(flags, [(False, False), (False, True), (True, False)])

    def test_edge_primitive_has_two_literal_types(self):
        for left, right in product(range(3), repeat=2):
            a = decision((F(1, 2), LEVELS[left], LEVELS[right]))["failure"]
            b = decision((F(64), LEVELS[left], LEVELS[right]))["failure"]
            self.assertEqual((a, b), (2 in (left, right), 1 in (left, right)))

    def test_triangle_comparison_does_not_need_exact_modes(self):
        edges = graph_edges(3, 7)
        self.assertFalse(bipartite(3, edges))
        self.assertEqual(max(cut(edges, bits) for bits in product(range(2), repeat=3)), 2)
        self.assertEqual(comparison_upper(3, edges, F(1, 2), 1), F(-1, 2))

    def test_bipartite_and_empty_controls(self):
        self.assertTrue(bipartite(4, ((0, 1), (1, 2), (2, 3), (3, 0))))
        self.assertTrue(bipartite(1, ()))
        self.assertEqual(comparison_upper(1, (), F(1, 2), 1), F(1, 2))

    def test_laminar_recognition(self):
        self.assertTrue(laminar(((0,), (0, 1), (2, 3), (0, 1, 2, 3))))
        self.assertFalse(laminar(((0, 1), (1, 2))))
        self.assertTrue(laminar(()))

    def test_splicing_paid_disjoint_witnesses(self):
        scopes = ((0, 1), (2, 3), (0, 1, 2, 3))
        self.assertEqual(minimal_uncertain(scopes, 7), (0, 1))
        source = splice(scopes, 7, {0: LEVELS[1:], 1: LEVELS[1:]}, (LEVELS[0],) * 4)
        self.assertTrue(all(decision(tuple(source[i] for i in scope))["failure"] for scope in scopes))

    def test_precision_inversion_breaks_inheritance(self):
        rows = [(decision((z,), 63, F(3, 4))["failure"],
                 decision((F(1), z), 127, F(3, 4))["failure"])
                for z in (F(127), F(255, 2), F(128))]
        self.assertEqual(rows, [(True, False), (False, True), (False, True)])

    def test_declared_invalid_inputs(self):
        for arguments in ((0, 0), (2, 2), (2, -1)):
            with self.assertRaises(ValueError):
                graph_edges(*arguments)
        with self.assertRaises(ValueError):
            laminar(((0,), (0,)))
        with self.assertRaises(ValueError):
            splice(((0, 1), (1, 2)), 3, {}, (0, 0, 0))
        with self.assertRaises(ValueError):
            comparison_upper(1, (), 0, 0)


if __name__ == "__main__":
    unittest.main()
