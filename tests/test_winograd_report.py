"""Independent metric audit must reject corruption, including exact-zero cases."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_winograd import audit_fields, scalar_metrics, transfer_rows


def test_metrics_expose_finite_and_identical_cases_without_infinite_psnr():
    reference = np.asarray([0., 1.], dtype=np.float32)
    exact = scalar_metrics(reference, reference)
    assert exact["identical"] and exact["psnr_unit_range"] is None
    actual = scalar_metrics(np.asarray([0., 0.]), reference)
    assert actual["rmse"] == pytest.approx(np.sqrt(.5))
    assert actual["relative_mse"] == 1
    assert actual["psnr_unit_range"] == pytest.approx(10 * np.log10(2))
    audit_fields(actual, actual)
    with pytest.raises(ValueError, match="rmse"):
        audit_fields(actual, {**actual, "rmse": actual["rmse"] + 1e-3})
    with pytest.raises(ValueError, match="identical"):
        audit_fields(exact, {**exact, "identical": False})


def test_source_stage_and_operand_transfers_remain_separate_and_explicitly_conditional():
    call = {"layer": "conv", "input_index": 0, "K": 256, "tile": 2,
            "operand_bits": 8, "operand_groups": 16,
            "source_bits": 8, "source_group": 32, "source_groups": 8}
    rows = transfer_rows({"cases": [{"case": "source8", "calls": [call]}]}, "test")
    assert len(rows) == 4
    assert all(row["conditional_not_measured_traffic"] for row in rows)
    assert {row["edge"] for row in rows} == {
        "encoded_operands", "independently_encoded_spatial_tiles"}
    selected = next(row for row in rows if row["edge"] == "encoded_operands"
                    and row["packing"] == "group-aligned")
    assert selected["transactions"] == 32
