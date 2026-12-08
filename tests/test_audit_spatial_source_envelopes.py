from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_spatial_source_envelopes import (
    check_record,
    check_scenarios,
    query_count,
    reconstruct,
)
from profile_spatial_source_envelopes import scenarios
from replay_spatial_joint_thresholds import query_table


def boundary_case():
    call = dict(
        shape=[5, 5, 384, 129],
        layer="stages.0.blocks.0.mlp.fc2",
        input_index=0,
        direct_edge_rows=9,
        retained_rows=25,
        source_price_evaluations=3,
        compiled_inverse_adds=40 * 129,
        compiled_inverse_halves=0,
        source_transform_adds=0,
        integer_square_values=0,
        dense_k256_n128_products=100 * 32768,
        retained_k256_n128_products=100 * 32768,
    )
    return reconstruct(
        call,
        np.full((1, 16), 8, np.uint8),
        np.array([0]),
        np.array([3]),
        True,
        np.zeros((49, 49), int),
    )


def test_independent_query_search_matches_all_price_seed_pairs():
    expected = query_table()
    for seed in range(-32, 17):
        for truth in range(-32, 17):
            assert query_count(seed, truth) == expected[seed + 32, truth + 32]


def test_tail_padding_edges_inverse_and_packed_strips():
    row = boundary_case()
    assert row["dense_matrix_vector_issues"] == 100
    assert row["final_vectors"] == 50
    assert row["inverse_add_uops"] == 80
    # Header64 + directory64 + tile strips4160/2112 + edge strips2368/1216.
    assert row["packed_source_bytes"] == 9984
    assert row["fixed_packed_bytes"]["8"] == 9728
    check_record(row, deepcopy(row))


@pytest.mark.parametrize(
    "field",
    [
        "dense_matrix_vector_issues",
        "final_vectors",
        "inverse_add_uops",
        "packed_source_bytes",
    ],
)
def test_missing_tail_or_transfer_cost_rejects(field):
    correct = boundary_case()
    damaged = deepcopy(correct)
    damaged[field] -= 1
    with pytest.raises(AssertionError, match=field):
        check_record(damaged, correct)


def test_complete_scenario_grid_and_aggregate_mutations():
    rows = [boundary_case()]
    original = list(scenarios(rows))
    check_scenarios(rows, original)
    missing = deepcopy(original[:-1])
    with pytest.raises(AssertionError):
        check_scenarios(rows, missing)
    for location in ("totals", "stages"):
        damaged = deepcopy(original)
        values = damaged[0][location]
        if location == "stages":
            values = values["0"]
        values["candidate"] -= 1
        with pytest.raises(AssertionError):
            check_scenarios(rows, damaged)
