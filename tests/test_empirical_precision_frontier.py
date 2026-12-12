from fractions import Fraction as F
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from empirical_precision_frontier import enumerate_thresholds, matched_frontiers


def test_unsafe_intermediate_precision_does_not_end_the_sweep():
    states, choices = enumerate_thresholds([[3, 2, 1]], [[0, 1, 0]], [10], [F(1, 2)])
    assert choices == [[3], [2], [1], [0]]
    assert [state["unsafe_rows"] for state in states] == [[0], [0], [1], [0]]
    assert min(state["payload_bits"] for state in states if state["unsafe_rows"] == [0]) == 40


def test_equal_score_safe_and_unsafe_rows_enter_atomically():
    states, choices = enumerate_thresholds([[1, 4, 5], [1, 4, 5]], [[0, 0, 0], [1, 0, 0]], [2, 2], [F(1, 2)])
    assert states[1]["tied_events"] == states[1]["entered_events"] == 2
    assert states[1]["unsafe_rows"] == [1]
    assert choices[1] == [0, 0]
    assert all(choice != [0, 3] and choice != [3, 0] for choice in choices)


def test_zero_score_control_and_exact_rational_boundary():
    states, choices = enumerate_thresholds([[0, F(1, 3), 2]], [[0, 0, 0]], [3], [F(1, 200)])
    assert states[0]["threshold"] is None and choices[0] == [3]
    assert states[1]["threshold"] == "0" and choices[1] == [0]
    assert states[2]["threshold"] == "1/3"
    assert all(state["unsafe_rows"] == [0] for state in states)


def test_common_positive_scale_preserves_the_whole_action_family():
    scores = [[F(1, 3), F(2, 3), 0], [2, 1, 3]]
    args = ([[0, 0, 0], [1, 0, 0]], [4, 4], [F(1, 2)])
    states, choices = enumerate_thresholds(scores, *args)
    scaled, other = enumerate_thresholds([[7 * value for value in row] for row in scores], *args)
    assert choices == other
    for first, second in zip(states, scaled, strict=True):
        assert {k: v for k, v in first.items() if k != "threshold"} == {
            k: v for k, v in second.items() if k != "threshold"
        }


def test_matched_comparison_retains_risk_and_cost_controls():
    source, _ = enumerate_thresholds([[1, 2, 3], [2, 3, 4]], [[1, 0, 0], [0, 0, 0]], [2, 2], [F(1, 2)])
    diagonal, _ = enumerate_thresholds([[2, 3, 4], [1, 2, 3]], [[1, 0, 0], [0, 0, 0]], [2, 2], [F(1, 2)])
    result = matched_frontiers(source, diagonal, 2, 0)
    assert result["by_risk"][0] == {"allowed_unsafe_rows": 0, "source": 64, "diagonal": 40}
    assert result["by_cost"][0] == {"allowed_payload_bits": 16, "source": 1, "diagonal": 1}


def test_invalid_domains_fail_instead_of_dropping_rows():
    for scores, targets, widths, budgets in (
        ([], [], [], [1]),
        ([[0, 0]], [[0, 0, 0]], [1], [1]),
        ([[-1, 0, 0]], [[0, 0, 0]], [1], [1]),
        ([[0, 0, 0]], [[0, 0, 0]], [F(1, 2)], [1]),
        ([[0, 0, 0]], [[0, 0, 0]], [1], [0]),
    ):
        with pytest.raises(ValueError):
            enumerate_thresholds(scores, targets, widths, budgets)
