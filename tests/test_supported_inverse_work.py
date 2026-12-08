from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from supported_inverse_work import SupportedInverseWork


def test_dense_count_matches_independently_known_inverse_graph():
    state = SupportedInverseWork(7)
    for _ in range(3):
        state.group(np.ones((4, 4, 7), bool), np.zeros((4, 7), bool))
    report = state.report()
    assert report["inverse_add_vectors"] == (28 * 3 - 4) * 7
    assert report["source_scale_vectors"] == 16 * 3 * 7
    assert report["leading_negation_vectors"] == 0


def test_all_zero_support_has_no_inverse_or_scale_actions():
    state = SupportedInverseWork(2, precombine=True)
    state.group(np.zeros((4, 4, 2), bool), np.ones((4, 2), bool))
    report = state.report()
    assert report["inverse_add_vectors"] == report["source_scale_vectors"] == 0
    assert report["known_zero_output_vectors"] == 8


def test_endpoint_pair_can_reuse_scale_without_reducing_scaled_vector_count():
    active = np.zeros((4, 4, 1), bool)
    active[[0, 3], 0] = True
    early, late = SupportedInverseWork(1), SupportedInverseWork(1, precombine=True)
    early.group(active, np.zeros((4, 1), bool))
    late.group(active, np.ones((4, 1), bool))
    a, b = early.report(), late.report()
    assert a["source_scale_vectors"] + a["weight_or_retirement_scale_vectors"] == 4
    assert b["source_scale_vectors"] + b["weight_or_retirement_scale_vectors"] == 3
    assert b["leading_negation_vectors"] == 1


def test_group_boundary_accumulation_is_not_reinitialized():
    active = np.zeros((4, 4, 1), bool)
    active[0, 0] = True
    state = SupportedInverseWork(1)
    state.group(active, np.zeros((4, 1), bool))
    assert state.report()["inverse_add_vectors"] == 0
    state.group(active, np.zeros((4, 1), bool))
    assert state.report()["inverse_add_vectors"] == 1


def test_bad_flags_are_rejected():
    with pytest.raises(ValueError):
        SupportedInverseWork(1).group(
            np.ones((4, 4, 1), bool), np.ones((4, 1), np.int32)
        )
