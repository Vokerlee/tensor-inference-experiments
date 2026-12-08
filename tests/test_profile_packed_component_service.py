"""Complete fixture replay includes zeros, all columns and both resource cases."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from profile_packed_component_service import profile
from test_audit_coherent46_headers import sample


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("active", [False, True])
def test_complete_current_fixture_pays_all_dispatches_and_inverse(
    tmp_path, packed, active
):
    source = sample(
        tmp_path, active=active, components=packed, format="fp16", rowwise=True
    )
    result = profile(source, ["coherent"])
    assert result["coverage"]["headers"] == {"coherent": 1}
    assert result["coverage"]["panel_dispatches"] == 1
    assert result["coverage"]["update_program_instances"] == 10
    assert len(result["dispatches"][0]["contracts"]) == 2
    expected = (36 if packed else 46) * active
    for total in result["totals"]["coherent"].values():
        assert total["array_vectors"] == expected
        assert total["fixed_fp32_return_bytes"] == expected * 512
        assert (
            total["strict_phase_slots"]
            == total["initialization_slots"]
            + total["coordinate_schedule_slots"]
            + total["inverse_slots"]
        )
        assert total["inverse_slots"] > 0
        assert total["state_update_write_bytes"] == 36 * 2
        assert (total["prefix_read_bytes"] == 0) == packed
    for program in result["update_programs"]:
        assert program["independent_trace_audit"]["complete"]
        assert len(program["trace_sha256"]) == 64
        assert "trace" not in program["schedule"]
    for condition in result["dispatches"][0]["contracts"].values():
        assert [c["column"] for c in condition["columns"]] == [0, 1, 2, 3, 5]
    assert (
        result["coverage"]["unique_update_traces"]
        < result["coverage"]["update_program_instances"]
    )


def test_incomplete_or_wrong_state_cases_reject(tmp_path):
    source = sample(tmp_path, format="bf16", rowwise=True)
    with pytest.raises(ValueError):
        profile(source, ["coherent"])
    with pytest.raises(ValueError):
        profile(source, ["absent"])
