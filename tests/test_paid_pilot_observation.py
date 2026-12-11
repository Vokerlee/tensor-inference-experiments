from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from paid_pilot_observation import costs, decisions, layout


def test_pilot_can_only_remove_full_gate_admissions():
    y = np.ones((3, 16, 63), dtype=np.float32)
    e = y * .005
    e[1, 0] = 100
    e[2, 1:] = 100
    a, b, low = decisions(e, y, np.zeros(3), np.zeros(3), 1., 1., .05, 1, 1.)
    assert a.tolist() == [True, False, False]
    assert b.tolist() == [True, False, True]
    assert np.array_equal(low, a & b)


def test_zero_pilot_reference_is_rejected():
    z = np.zeros((1, 16, 63), dtype=np.float32)
    a, b, low = decisions(z, z, np.zeros(1), np.zeros(1), 1., 1., .05, 1, 1.)
    assert not (a | b | low).any()


def test_geometric_off_is_before_preparation_even_if_full_gate_accepts():
    plan = layout([128, 768, 192], None)
    c = costs(plan, np.ones(2, dtype=bool), np.ones(2, dtype=bool), 1)
    assert not c['enabled']
    assert np.all(c['issue_cost'] == 1) and c['preparation_lhs_bytes'] == 0
    assert not c['extra_pe_program_bytes'].any()


def test_abort_pays_full_preparation_but_only_pilot_issues():
    plan = layout([16, 2880, 1152], 1024)
    c = costs(plan, np.array([False]), np.array([False]), 1)
    assert c['issue_cost'][0] == pytest.approx(1 + 63 / 1024 + 2 / 9 / 16)
    assert c['observer_rows'][0] == 1
    assert c['quantization_elements'][0] == 2880
    assert c['preparation_lhs_bytes'] > 0


def test_pilot_is_reused_and_full_continuation_does_not_double_count_rows():
    plan = layout([16, 2880, 1152], 1024)
    c = costs(plan, np.array([True]), np.array([True]), 8)
    assert c['observer_rows'][0] == 16
    assert c['issue_cost'][0] == pytest.approx(63 / 1024 + 2 / 9 + 12 / 23)
    assert c['extra_pe_program_bytes'][0, 0, 0] == 2 * 1152 * 2880 / 64 + 2 * 725760
    assert c['extra_pe_program_bytes'][0, 1, 0] == (2 * 1152 * 2880 + 2 * 725760) / 64


def test_batch_unknown_groups_are_bounds_and_capacity_is_explicit():
    plan = layout([16, 2880, 1152], 1024)
    assert plan['groups'] == 64 and plan['prepared_bank_bytes'] == 725760
    assert plan['capacity_legal'] and not plan['other_groups_observed']
    c = costs(plan, np.array([False, True]), np.array([False, True]), 1)
    assert np.all(c['extra_pe_program_bytes'][..., 0] <= c['extra_pe_program_bytes'][..., 1])
    assert c['extra_tile_setups'][0, 1, 1] > c['extra_tile_setups'][0, 1, 0]


def test_invalid_scope_and_unfittable_observation_bank_are_not_credited():
    with pytest.raises(ValueError):
        layout([16, 2880, 1152], 1023)
    with pytest.raises(ValueError):
        layout([16, 2880, 1152], 1024, planes=3)


def test_source_streams_and_vector_statistics_are_separate_from_pe_programming():
    c = costs(layout([16, 2880, 1152], 1024), np.array([False]), np.array([False]), 1)
    assert c['general_to_argument_source_bytes'][0] == 6 * 2880 + 2 * 16 * 2880
    assert c['general_candidate_write_bytes'][0] == 3 * 2880
    assert c['norm_square_elements'][0] == 126
    assert c['source_statistic_groups'][0] == 12
    assert c['general_to_argument_bank_bytes'] == 725760 / 64
