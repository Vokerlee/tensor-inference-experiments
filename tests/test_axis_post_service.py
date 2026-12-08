from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from axis_post_service import floors


def test_fewer_multiplies_can_leave_independent_pipeline_demand_unchanged():
    early = floors(100, 150, 100, 100, 2)
    late = floors(100, 150, 75, 75, 2)
    assert (
        early["independent_1wide_pipelines"]
        == late["independent_1wide_pipelines"]
        == 100
    )
    assert early["shared_alu"] > late["shared_alu"]


def test_inverse_adds_can_hide_a_scale_stage_gain():
    assert (
        floors(100, 180, 100, 100, 1)["independent_1wide_pipelines"]
        == floors(100, 180, 50, 50, 1)["independent_1wide_pipelines"]
        == 180
    )


def test_postprocessing_can_dominate_array_vector_service():
    assert floors(100, 150, 100, 100, 1)["shared_alu"] == 350


def test_invalid_rates_do_not_become_timing_estimates():
    with pytest.raises(ValueError):
        floors(100, 150, 100, 100, 0)
