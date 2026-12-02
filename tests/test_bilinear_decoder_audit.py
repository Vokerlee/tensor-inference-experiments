"""Wrong rank, K/N padding and scale widths must invalidate output ledgers."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
import json

import report_bilinear_decoder as audit
from report_bilinear_decoder import audit_call


def test_dense_replay_allows_an_explicit_false_zero_aware_flag(tmp_path, monkeypatch):
    reference = {
        "kind": "sana-bilinear-decoder-controls",
        "status": "complete",
        "settings": {"count": 4, "zero_aware": False},
        "cases": [{"case": name} for name in audit.CASES],
        "experiments": {"dirty": False},
        "engine": {"dirty": False},
        "input_sha256": "inputs",
        "input_manifest_sha256": "manifest",
        "product_backend": "engine",
        "product_library_sha256": "library",
        "checkpoint": {"revision": "frozen"},
    }
    path = tmp_path / "report.json"
    path.write_text(json.dumps(reference))
    actual = {
        **reference,
        "settings": {"count": 4, "zero_aware": True},
        "dense_control_report_sha256": audit.digest(path),
    }
    monkeypatch.setattr(audit, "verify_source", lambda *args: None)
    assert audit.load_dense_reference(actual, tmp_path) == reference
    actual["settings"]["count"] = 3
    with pytest.raises(ValueError, match="settings differ"):
        audit.load_dense_reference(actual, tmp_path)


def test_flat46_partial_count_does_not_square_a_separable_rank():
    call = sfc_record()
    call.update(
        real_products=46,
        integer_partial_vectors=736,
        activation_groups=368,
        activation_scale_logical_bits=11776,
        output_dequant_scalar_multiplications=94944,
    )
    assert audit_call(call, "mixed-linear-sfc4-46", False) == 736
    call["real_products"] = 49
    with pytest.raises(ValueError, match="real-product"):
        audit_call(call, "mixed-linear-sfc4-46", False)


def test_optional_hermitian_case_requires_explicit_declaration():
    report = {"settings": {}}
    assert audit.expected_cases(report) == list(audit.CASES)
    report["settings"]["include_hermitian46"] = True
    assert audit.expected_cases(report) == [*audit.CASES, "mixed-linear-sfc4-46"]
    report["settings"]["include_hermitian46"] = "true"
    with pytest.raises(ValueError):
        audit.expected_cases(report)


def sfc_record():
    return {
        "input_shape": [1, 257, 5, 7],
        "output_shape": [1, 129, 5, 7],
        "K": 256,
        "N": 128,
        "tile": 4,
        "integer_partial_vectors": 784,
        "activation_groups": 392,
        "activation_scale_logical_bits": 12544,
        "output_dequant_scalar_multiplications": 101136,
        "activation_bits": 8,
        "weight_bits": 8,
        "activation_scale_bits_per_group": 32,
        "weight_scale_bits_per_group": 32,
    }


def test_rectangular_rank_and_partial_windows_have_independent_count():
    assert audit_call(sfc_record(), "mixed-linear-sfc4", False) == 784


@pytest.mark.parametrize(
    "field,value",
    [
        ("integer_partial_vectors", 576),
        ("N", 129),
        ("activation_scale_logical_bits", 6272),
        ("output_dequant_scalar_multiplications", 50568),
    ],
)
def test_damaged_rank_padding_or_scale_dequantization_is_rejected(field, value):
    call = sfc_record()
    call[field] = value
    with pytest.raises(ValueError):
        audit_call(call, "mixed-linear-sfc4", False)


def test_narrow_control_uses_bf16_k128_in_both_algorithm_cases():
    call = {
        "input_shape": [1, 128, 5, 7],
        "output_shape": [1, 129, 5, 7],
        "K": 128,
        "N": 128,
        "tile": 4,
        "floating_partial_vectors": 288,
    }
    for case in ("mixed-linear-f2", "mixed-linear-sfc4"):
        assert audit_call(call, case, True) == 288


def execution_record():
    return {
        "product_invocations": 1,
        "dense_plane_rows": 8,
        "selected_plane_rows": 4,
        "dense_row_n128_windows": 16,
        "selected_row_n128_windows": 8,
        "dense_weight_planes": 2,
        "selected_weight_planes": 1,
        "nonfinite_rhs_planes": 0,
        "lhs_scalar_values_inspected": 32,
        "rhs_scalar_values_inspected": 1032,
        "lhs_scalar_values_gathered": 0,
        "output_scalar_values_scattered": 516,
        "output_scalar_values_zero_initialized": 1032,
    }


def test_per_layer_counts_must_cover_the_complete_aggregate():
    counts = execution_record()
    case = {
        "calls": [
            {"product_execution": counts.copy()},
            {"product_execution": counts.copy()},
        ],
        "product_execution": {key: 2 * value for key, value in counts.items()},
    }
    audit.audit_layer_totals(case)
    case["calls"][1]["product_execution"]["selected_row_n128_windows"] -= 1
    with pytest.raises(ValueError, match="case aggregate"):
        audit.audit_layer_totals(case)
    del case["calls"][1]["product_execution"]
    with pytest.raises(ValueError, match="coverage"):
        audit.audit_layer_totals(case)


def test_selected_accounting_remains_distinct_from_dense_geometry():
    assert audit.audit_execution(execution_record(), 16) == 8


@pytest.mark.parametrize(
    "field,value",
    [
        ("dense_row_n128_windows", 15),
        ("selected_row_n128_windows", 17),
        ("selected_plane_rows", -1),
        ("selected_weight_planes", True),
        ("lhs_scalar_values_inspected", 7),
    ],
)
def test_execution_counter_corruption_is_rejected(field, value):
    counters = execution_record()
    counters[field] = value
    with pytest.raises(ValueError):
        audit.audit_execution(counters, 16)


def test_comparison_checks_bytes_instead_of_trusting_runner_flag(monkeypatch):
    record = {"case": "mixed-linear-sfc4", "calls": [{"layer": "conv"}]}
    values = {"raw": np.array([0.0], np.float32), "images": np.array([0.0], np.float32)}
    expected = {key: value.copy() for key, value in values.items()}
    expected["raw"][0] = -0.0
    monkeypatch.setattr(audit, "load_arrays", lambda *args: expected)
    with pytest.raises(ValueError, match="output bytes"):
        audit.compare_dense_case(Path("unused"), record, record, values)


def test_different_layer_ledger_cannot_supply_a_byte_identical_control():
    baseline = {"case": "mixed-linear-f2", "calls": [{"layer": "other"}]}
    actual = {"case": "mixed-linear-f2", "calls": [{"layer": "conv"}]}
    with pytest.raises(ValueError, match="layer ledger"):
        audit.compare_dense_case(Path("unused"), baseline, actual, {})
