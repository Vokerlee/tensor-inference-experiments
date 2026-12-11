from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from column_query_screen import cap_values, certificates, energies, paid_costs, resource_plan


def test_last_panel_keeps_real_energy_and_explicit_padding_width():
    y = np.ones((2, 192)); z = np.stack((y * 2, y))
    e, r = energies(y, z)
    np.testing.assert_array_equal(e, [[256., 128.], [0., 0.]])
    np.testing.assert_array_equal(r, [256., 128.])
    p = resource_plan([2, 768, 192], None)
    assert p['logical_weight_bf16_bytes'] == 2 * 768 * 192
    assert p['programmed_padded_weight_bytes'] == 2 * 768 * 256


def test_global_cap_is_not_divided_among_panels():
    e = np.zeros((1, 3)); r = np.ones(3)
    u = cap_values(e, np.array([[1.]]), 6., 6., 6.)
    c = certificates(e, r, u)
    np.testing.assert_array_equal(c['cap_upper_by_prefix'][0, 0, 0, 0], [6., 6., 6., 0.])
    np.testing.assert_array_equal(c['cap_upper_by_prefix'][0, 3, 0, 0], [18., 12., 6., 0.])


def test_zero_reference_never_accepts_zero_error():
    c = certificates(np.zeros((1, 3)), np.zeros(3), np.zeros((1, 7, 3)))
    assert not c['accepted_by_prefix'].any()


def test_oracle_positive_reference_tie_and_exhaustive_subset_feasibility():
    e = np.zeros((1, 3)); r = np.array([0., 1., 0.])
    u = np.broadcast_to(np.array([[[.05 ** 2, 0., 0.]]]), (1, 7, 3)).copy()
    # Total-cap slots must hold one common scalar, independent of panel index.
    u[:, :3] = .05 ** 2
    c = certificates(e, r, u)
    assert c['orders'][0, 3, 1, 3, 0] == 1
    assert c['accepted_by_prefix'][0, 3, 1, 3, 0, 1]
    for cap in range(7):
        for count in range(4):
            feasible = False
            for subset in combinations(range(3), count):
                rest = [j for j in range(3) if j not in subset]
                upper = (u[0, cap, 0] if count < 3 else 0.) if cap < 3 else u[0, cap, rest].sum()
                lower = r[list(subset)].sum()
                feasible |= lower > 0 and upper <= .05 ** 2 * lower
            assert bool(c['accepted_by_prefix'][0, cap, 1, 3, 0, count]) == feasible


def test_column_programming_owns_only_query_weights_in_homogeneous_case():
    p = resource_plan([16, 2880, 1152], 1024)
    c = paid_costs(p, np.ones((1, 9), dtype=bool))
    assert c['enabled'].tolist() == [True] * 4 + [False] * 5
    assert c['issue_cost'][0, 0] == pytest.approx(12 / 23 + 1 / 9)
    np.testing.assert_array_equal(c['extra_pe_program_bytes'][0, 0], [16384., 110592.])
    assert np.all(c['issue_cost'][..., 4:] == 1)
    assert not c['served_low'][..., 4:].any()


def test_conv_geometric_off_is_before_all_query_and_metadata_work():
    c = paid_costs(resource_plan([128, 768, 192], None), np.ones(2, dtype=bool))
    assert not c['enabled'].any() and np.all(c['issue_cost'] == 1)
    assert not c['extra_pe_program_bytes'].any() and not c['source_norm_elements'].any()


def test_independent_group_panel_sets_do_not_get_free_full_call_reuse():
    with pytest.raises(ValueError):
        resource_plan([16, 2880, 1152], 1024, common_panel_set=False)


def test_reduction_tile_padding_is_paid_and_matches_fixed_lhs_vectors():
    p = resource_plan([16, 2880, 1152], 1024)
    assert p['high_reduction_padded'] == 2944 and p['low_reduction_padded'] == 3072
    c = paid_costs(p, np.ones((1, 9), dtype=bool))
    assert c['argument_reservation_bytes'] == 929792
    assert c['generated_argument_padding_bytes'][0, 0] == 29696
    np.testing.assert_array_equal(c['general_to_argument_source_bytes'] + c['generated_argument_padding_bytes'], c['lhs_issue_bytes'])
    np.testing.assert_array_equal(c['valid_k_extra_pe_program_bytes'][0, 0], [11520., 103680.])
