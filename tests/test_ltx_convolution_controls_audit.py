"""Corrupted replay evidence must fail before being accepted."""

import ast
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import array_identity
from audit_ltx_convolution_controls import (
    SOURCES,
    check_metrics,
    products,
    same_bytes,
    weight_arrays,
)


def test_signed_zero_and_dtype_are_part_of_the_replayed_contract():
    with pytest.raises(ValueError):
        same_bytes(np.array([0], np.float32), np.array([-0.0], np.float32))
    with pytest.raises(ValueError):
        same_bytes(np.array([1], np.float32), np.array([1], np.float64))


def test_external_weight_values_require_identity_and_safe_relative_paths(tmp_path):
    weights = dict(
        weight_codes=np.ones((1, 256, 1), np.int8),
        weight_scales=np.ones((1, 1, 1), np.float32),
    )
    row = dict(
        arrays="case.npz",
        contains_encoded_weights=False,
        encoded_weight_identities={k: array_identity(v) for k, v in weights.items()},
    )
    np.savez(tmp_path / "case.npz", **weights)
    actual = weight_arrays(tmp_path, row, {})
    for key in weights:
        same_bytes(actual[key], weights[key])
    with pytest.raises(ValueError, match="requires"):
        weight_arrays(None, row, {})
    weights["weight_codes"][0, 0, 0] = 2
    np.savez(tmp_path / "case.npz", **weights)
    with pytest.raises(ValueError, match="identity"):
        weight_arrays(tmp_path, row, {})
    row["arrays"] = "../case.npz"
    with pytest.raises(ValueError, match="escapes"):
        weight_arrays(tmp_path, row, {})


def test_encoded_product_and_issue_counter_corruption_are_detected():
    arrays = dict(
        codes=np.ones((1, 2, 1, 256), np.int8),
        scales=np.ones((1, 2, 1), np.float32),
        plane_products=np.full((1, 2, 1), 256, np.float32),
        lhs_nonzero=np.ones((1, 2, 1), bool),
        rhs_nonzero=np.ones((1, 1, 1), bool),
    )
    weights = dict(
        weight_codes=np.ones((1, 256, 1), np.int8),
        weight_scales=np.ones((1, 1, 1), np.float32),
    )
    row = dict(
        activation_groups=2,
        integer_partial_vectors=2,
        conditional_zero_gated_vectors=2,
        output_dequant_scalar_multiplications=4,
        activation_scale_logical_bits=64,
        weight_code_bytes=256,
        weight_scale_bytes=4,
        source_code_bytes=512,
        source_scale_bytes=8,
        logical_real_products=1,
        logical_source_rows=2,
        Kgroups=1,
        Npanels=1,
        one_n128_k256_rhs_code_bytes=32768,
        all_planes_n128_k256_rhs_code_bytes=32768,
        prepared_rhs_flag_bytes=1,
        source_lhs_flag_bytes=2,
    )
    _, counts = products(arrays, weights, row)
    assert counts["integer_dot_values"] == 2
    row["conditional_zero_gated_vectors"] = 1
    with pytest.raises(ValueError, match="count"):
        products(arrays, weights, row)
    row["conditional_zero_gated_vectors"] = 2
    arrays["plane_products"][0, 0, 0] += 1
    with pytest.raises(ValueError, match="value bytes"):
        products(arrays, weights, row)


def test_error_metrics_recomputed_from_the_actual_outputs():
    expected = np.ones((2, 1, 2, 4, 4), np.float64)
    actual = np.full(expected.shape, 2, np.float32)
    errors = np.array([32, 32], np.float64)
    row = dict(pooled_sse=64, relative_rms=1, maximum_region_relative_rms=1)
    check_metrics(actual, expected, row, errors)
    errors[1] = 31
    with pytest.raises(ValueError, match="per-region"):
        check_metrics(actual, expected, row, errors)
    with pytest.raises(ValueError):
        check_metrics(actual, expected, dict(row, pooled_sse=63))


def test_fingerprints_cover_local_module_imports():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    declared = set(SOURCES)
    for name in declared:
        tree = ast.parse((scripts / name).read_text())
        for node in tree.body:
            modules = (
                [node.module]
                if isinstance(node, ast.ImportFrom) and node.module
                else (
                    [item.name for item in node.names]
                    if isinstance(node, ast.Import)
                    else []
                )
            )
            for module in modules:
                relative = module.split(".")[0] + ".py"
                if (scripts / relative).is_file():
                    assert relative in declared, (name, relative)
