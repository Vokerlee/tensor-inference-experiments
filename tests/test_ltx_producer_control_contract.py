"""Full producer A16 controls must preserve every paired state and frame byte."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ltx_adaptive_projection import (
    require_statistic_mode,
    require_unchanged_producer_control,
)


def report():
    return {
        "case": "w8-panel-a16",
        "settings": {"residual_statistics": "producer-rms"},
        "steps": [
            {"latent_metrics_vs_weight_baseline_case": {"identical_bytes": True}}
            for _ in range(3)
        ],
        "weight_baseline_frame_bytes_match": True,
    }


def test_unchanged_control_requires_all_states_and_final_frames():
    control = report()
    require_unchanged_producer_control(control)
    assert control["producer_a16_matches_weight_baseline_bytes"] is True
    for field in ("step", "frames", "empty"):
        changed = report()
        if field == "step":
            changed["steps"][1]["latent_metrics_vs_weight_baseline_case"][
                "identical_bytes"
            ] = False
        elif field == "frames":
            changed["weight_baseline_frame_bytes_match"] = False
        else:
            changed["steps"] = []
        with pytest.raises(ValueError, match="A16 control changed"):
            require_unchanged_producer_control(changed)


@pytest.mark.parametrize(
    "case,granularity,baseline",
    [
        ("original", "row-bound", "control"),
        ("w8-adaptive", "panel", "control"),
        ("w8-panel-a16", "row-bound", None),
    ],
)
def test_invalid_producer_comparisons_are_rejected(case, granularity, baseline):
    with pytest.raises(ValueError, match="producer RMS mode"):
        require_statistic_mode(
            SimpleNamespace(
                residual_statistics="producer-rms",
                case=case,
                selection_granularity=granularity,
                weight_baseline_case=baseline,
            )
        )


def test_adaptive_whole_row_mode_keeps_the_explicit_weight_control():
    require_statistic_mode(
        SimpleNamespace(
            residual_statistics="producer-rms",
            case="w8-adaptive",
            selection_granularity="row-bound",
            weight_baseline_case=Path("control"),
        )
    )
