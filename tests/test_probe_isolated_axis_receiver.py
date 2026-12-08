from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_isolated_axis_receiver import historical_axis


@pytest.mark.parametrize("axis", ["row", "column"])
def test_historical_axis_requires_uniform_matching_case_names(axis):
    report = dict(operators=[dict(cases={"weight-" + axis: {}, axis + "-early": {}})])
    assert historical_axis(report) == axis
    report["axis"] = axis
    assert historical_axis(report) == axis
    report["axis"] = "column" if axis == "row" else "row"
    with pytest.raises(ValueError):
        historical_axis(report)


@pytest.mark.parametrize("operators", [[], [dict(cases={})]])
def test_missing_historical_operator_contract_is_rejected(operators):
    with pytest.raises(ValueError):
        historical_axis(dict(axis="column", operators=operators))
