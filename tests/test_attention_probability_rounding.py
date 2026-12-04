"""A mass-exact counterexample and independent transferred-error identities."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from attention_probability_rounding import controls, encode, transfer_identity


def test_exact_mass_does_not_imply_smaller_receiving_error():
    p = np.array([[255, 0.49, 0.49, 0.02]]) / 256
    v = np.array([[0], [1], [-1], [0]])
    out, masses = controls(p, v, group=4)
    assert abs(masses["prefix8"][0]) < 1e-15
    assert abs(masses["nearest8"][0]) > 0.003
    assert out["native"][0, 0] == out["nearest8"][0, 0] == 0
    assert out["prefix8"][0, 0] == -1 / 256


def test_prefix_bounds_and_weighted_identity_on_finite_sequences():
    rng = np.random.default_rng(20261204)
    for length in (1, 7, 64, 261):
        p = rng.random((4, length))
        codes, scale = encode(p, "prefix8")
        errors = p - codes * scale
        assert np.all(np.abs(np.cumsum(errors, axis=1)) <= scale / 2 + 1e-12)
        for e in errors:
            v = rng.normal(size=(length, 8))
            terms, bound = transfer_identity(e, v)
            np.testing.assert_allclose(terms, e @ v, atol=1e-13)
            assert np.linalg.norm(e @ v) <= bound + 1e-13


def test_integer_translation_ties_and_constant_value_correction():
    # Prefix half-up must not emit 256 when an integer-255 step follows a tie.
    p = np.array([[0.5, 255, 0.5]])
    codes, _ = encode(p, "prefix8")
    assert codes.max() == 255
    p = np.array([[255, 0.49, 0.49, 0.02]]) / 256
    v = np.full((4, 3), 2.0)
    out, _ = controls(p, v, group=4)
    for mode in ("nearest8", "prefix8", "fp8"):
        np.testing.assert_allclose(out[mode + "-centered"], out["native"], atol=1e-15)
