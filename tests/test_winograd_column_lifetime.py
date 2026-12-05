from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from winograd_column_lifetime import Geometry, footprint, inverse_columns
from array_evidence_audit import array_identity
from exact_dyadic_packing import normalize_integer
from probe_winograd_column_lifetime import check_output
from producer_exact_winograd import execute_codes, prepare_source
from winograd_precision_control import coefficients


def test_storage_components_and_source_format_are_explicit():
    small = footprint(Geometry(4, 4, 1024, 129))
    larger = footprint(Geometry(8, 8, 1024, 129))
    assert small["argument_peak_bytes"] == sum(small["argument_components"].values())
    assert small["result_peak_bytes"] == sum(small["result_components"].values())
    assert larger["regions"] == small["regions"] * 4
    assert larger["result_peak_bytes"] == small["result_peak_bytes"] * 4
    assert larger["argument_peak_bytes"] > small["argument_peak_bytes"]
    assert small["prepared_plane_programming_events"] == 16 * 4 * 2
    float_stage = footprint(Geometry(4, 4, 1024, 129, transform_word_bytes=4))
    assert (
        float_stage["argument_components"]["first_stage_source"]
        == 2 * small["argument_components"]["first_stage_source"]
    )
    raw = footprint(
        Geometry(4, 4, 1024, 129, source_word_bytes=2, transform_word_bytes=4)
    )
    assert raw["argument_components"]["source_exponents"] == 0
    assert (
        raw["argument_components"]["resident_source"]
        == 2 * small["argument_components"]["resident_source"]
    )


def test_column_replay_preserves_coordinate_k_order_and_matches_fixed_backend():
    rng = np.random.default_rng(42)
    pieces = rng.normal(size=(4, 4, 4, 7, 5)).astype(np.float32)
    visits = []

    def provider(i, j, k):
        visits.append((i, j, k))
        return pieces[k, i, j]

    actual = inverse_columns(provider, groups=4, windows=7, outputs=5)
    expected_visits = [(i, j, k) for j in range(4) for k in range(4) for i in range(4)]
    assert visits == expected_visits
    accumulator = pieces[0].copy()
    for group in range(1, 4):
        accumulator += pieces[group]
    grid = torch.from_numpy(accumulator).permute(2, 3, 0, 1)
    a = torch.tensor([[1, 1, 1, 0], [0, 1, -1, -1]], dtype=torch.float32)
    np.testing.assert_array_equal(actual, (a @ grid @ a.T).numpy())


def test_reject_invalid_geometry_or_product_shape():
    with pytest.raises(ValueError):
        Geometry(0, 4, 256, 128)
    with pytest.raises(ValueError):
        inverse_columns(
            lambda *a: np.zeros((2, 2), np.float64), groups=1, windows=2, outputs=2
        )


@pytest.mark.parametrize("zeros", [False, True])
def test_complete_scaled_group_and_n_panel_replay(zeros):
    rng = np.random.default_rng(16)
    patches = rng.normal(size=(2, 257, 6, 6)).astype(np.float32)
    if zeros:
        patches[:] = 0
    weights = rng.normal(size=(129, 257, 3, 3)).astype(np.float32)
    bias = rng.normal(size=129).astype(np.float32)
    source = prepare_source(patches)
    expanded = np.broadcast_to(source.exponents[None], (16, *source.exponents.shape))
    code, exponents, _ = normalize_integer(source.codes, expanded)
    _, kernel = coefficients(source.grid.reconstructed().numpy(), weights)
    expected, _ = execute_codes(code, exponents, kernel, bias)
    actual, products = check_output(
        patches, weights, bias, dict(output_identity=array_identity(expected))
    )
    np.testing.assert_array_equal(actual, expected)
    assert len(products) == 16 * 2 * 2


def test_floating_microbatch_controls_charge_real_reuse_tradeoffs():
    full = footprint(Geometry(8, 8, 1024, 1024, transform_word_bytes=4))
    repeat_context = footprint(
        Geometry(
            8,
            8,
            1024,
            1024,
            transform_word_bytes=4,
            transform_rows=64,
            stage_policy="reuse",
        )
    )
    repeat_transform = footprint(
        Geometry(
            8,
            8,
            1024,
            1024,
            transform_word_bytes=4,
            transform_rows=64,
            stage_policy="recompute",
        )
    )
    assert repeat_context["argument_peak_bytes"] < full["argument_peak_bytes"]
    assert (
        repeat_transform["argument_peak_bytes"] < repeat_context["argument_peak_bytes"]
    )
    assert (
        repeat_context["prepared_plane_programming_events"]
        == full["prepared_plane_programming_events"] * 4
    )
    assert repeat_context["source_transform_adds"] == full["source_transform_adds"]
    assert (
        repeat_transform["prepared_plane_programming_events"]
        == full["prepared_plane_programming_events"]
    )
    assert (
        repeat_transform["source_transform_adds"] * 2
        == full["source_transform_adds"] * 3
    )
    assert (
        repeat_transform["source_transform_value_reads"]
        == full["source_transform_value_reads"] * 2
    )
