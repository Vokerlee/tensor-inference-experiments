from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from microscale_source_observer import CASES, FREE_FP4, observe


def test_matched_sources_preserve_zero_rows_and_do_not_charge_padded_values():
    x = np.zeros((2, 3, 37), np.float32)
    x[1] = np.arange(37, dtype=np.float32)
    record, saved = observe(x)
    assert set(record["cases"]) == set(CASES)
    for name, result in record["cases"].items():
        error = saved[name + "_error_squared"]
        assert error.shape == (2, 3) and np.isfinite(error).all()
        assert not error[0].any()
        assert result["sum_squared_error"] == error.sum()
        assert result["counts"]["source_values"] == x.size
        assert "source_step_output_multiplies" not in result["counts"]
        assert "virtual_sign_product_opportunities" not in result["counts"]
    # 6 rows, 19 packed payload bytes and two 4-byte microgroup scales.
    assert record["cases"][FREE_FP4]["counts"]["proposed_source_layout_bytes"] == 6 * 27


def test_free_microgroup_scales_are_an_explicit_stronger_quality_control():
    x = np.full((1, 2, 256), 121, np.float32)
    record, _ = observe(x)
    cases = record["cases"]
    assert cases[FREE_FP4]["sum_squared_error"] == 0
    assert cases["integer-fp4-m10"]["sum_squared_error"] == x.size
    assert cases["integer-fp4-m10-ceil"]["sum_squared_error"] == x.size * 23**2


def test_all_zero_sources_do_not_invent_relative_errors():
    record, saved = observe(np.zeros((1, 2, 7), np.float32))
    assert record["reference_squared_energy"] == 0
    assert all(result["relative_l2"] is None for result in record["cases"].values())
    assert all(not value.any() for value in saved.values())
    with pytest.raises(ValueError):
        observe(np.zeros((1, 2, 257), np.float32))
