from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common_k_precision import Source, direct_frontend, encode, receive
from winograd_column_scatter import assemble_tiles


def problem():
    rng = np.random.default_rng(42)
    w = rng.integers(-127, 128, (16, 512, 128), dtype=np.int16).astype(np.int8)
    sources = []
    for _ in range(2):
        q = rng.integers(-127, 128, (16, 4, 256), dtype=np.int32)
        sources.append(Source(q, np.ones((16, 4), np.float32)))
    return sources, w, np.ones((2, 16, 128), np.float32)


def independent_inverse(products):
    a = np.array([[1, 1, 1, 0], [0, 1, -1, -1]], np.float64)
    spatial = np.einsum("ip,pqwn,jq->wnij", a, products.reshape(4, 4, 4, 128), a)
    return assemble_tiles(spatial.astype(np.float32))


@pytest.mark.parametrize("kind", ["signed8", "affine", "nested"])
def test_integer_reduction_matches_independent_full_k_and_inverse(kind):
    sources, w, steps = problem()
    if kind == "affine":
        center = np.full((16, 4), 63, np.int16)
        sources = [replace(s, centers=center) for s in sources]
    if kind == "nested":
        flags = np.zeros((16, 4), bool)
        flags[:, ::2] = True
        sources = [replace(s, coarse=flags) for s in sources]
    reconstructed = []
    for source in sources:
        q = source.codes.astype(np.int64)
        if source.centers is not None:
            q += source.centers[..., None]
        if source.coarse is not None:
            q *= np.where(source.coarse[..., None], 2, 1)
        reconstructed.append(q)
    expected = np.concatenate(reconstructed, axis=-1).astype(np.float64) @ w.astype(
        np.float64
    )
    actual, work = receive(sources, w, steps, deferred=True)
    np.testing.assert_array_equal(actual, independent_inverse(expected))
    assert work["k_integer_additions"] == 16 * 4 * 128
    assert work["source_scale_products"] == 16 * 4 * 128
    assert work["inverse_fp32_additions"] == 24 * 4 * 128


def test_sparse_high_is_executed_and_checked_against_dense_reference():
    sources, w, steps = problem()
    q = sources[0].codes.copy()
    q[:, :, 0] = 254
    q[:, :, 1] = -254
    sources[0] = replace(sources[0], codes=q)
    actual, work = receive(sources, w, steps, deferred=True)
    expected = np.concatenate([s.codes for s in sources], axis=-1).astype(
        np.float64
    ) @ w.astype(np.float64)
    np.testing.assert_array_equal(actual, independent_inverse(expected))
    assert work["sparse_high_vectors"] == 64
    assert work["sparse_128_lane_steps"] == 128
    assert work["independent_dot_words_checked"] == 2 * 16 * 4 * 128


def test_affine_zero_constant_and_live_nested_selection():
    values = np.zeros((16, 4, 512), np.float32)
    z = encode(values, mode="zero-point8")
    assert not z.codes.any() and not z.centers.any()
    values[:, :, 0] = 127
    values[:, :, 1] = -127
    candidate = encode(values, mode="nested-s4")
    assert not candidate.coarse[:, :, 0].any()
    assert candidate.coarse[:, :, 1].all()  # No HIGH: explicit coarse fallback.
    assert candidate.codes[0, 0, 0] == 254
    assert candidate.codes[0, 0, 1] == -254
    assert np.all(candidate.steps == 0.5)


def test_source_transform_matches_independent_exact_matrix_algebra():
    rng = np.random.default_rng(6)
    patches = rng.integers(-16, 17, (2, 256, 6, 6)).astype(np.float32)
    b = np.array(
        [[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], np.float32
    )
    windows = np.concatenate(
        [patches[:, :, y : y + 4, x : x + 4] for y in (0, 2) for x in (0, 2)]
    )
    expected = (b @ windows @ b.T).transpose(2, 3, 0, 1).reshape(16, 8, 256)
    np.testing.assert_array_equal(direct_frontend(patches), expected)


def test_reject_incompatible_grid_or_unsupported_k():
    sources, w, steps = problem()
    changed = steps.copy()
    changed[1] *= 2
    with pytest.raises(ValueError, match="common weight"):
        receive(sources, w, changed, deferred=True)
    sources[1] = replace(sources[1], steps=2 * sources[1].steps)
    with pytest.raises(ValueError, match="common source"):
        receive(sources, w, steps, deferred=True)
    with pytest.raises(ValueError, match="K256/K512"):
        receive(
            sources * 2, np.tile(w, (1, 2, 1)), np.tile(steps, (2, 1, 1)), deferred=True
        )


def test_early_and_late_agree_for_exact_integer_grids_with_bias():
    sources, w, steps = problem()
    bias = np.arange(128, dtype=np.float32)
    early, early_work = receive(sources, w, steps, deferred=False, bias=bias)
    late, late_work = receive(sources, w, steps, deferred=True, bias=bias)
    np.testing.assert_array_equal(early, late)
    assert early_work["inverse_fp32_additions"] == 52 * 4 * 128
    assert late_work["source_scale_products"] * 2 == early_work["source_scale_products"]


@pytest.mark.parametrize("reduction", ["source-scaled", "fully-scaled"])
def test_fp32_reduction_keeps_local_activation_grids(reduction):
    sources, w, steps = problem()
    sources = [
        replace(s, steps=s.steps * factor) for s, factor in zip(sources, (0.25, 0.5))
    ]
    if reduction == "fully-scaled":
        steps[1] *= 0.5
    products = sum(
        (
            source.codes.astype(np.float64)
            @ w[:, group * 256 : (group + 1) * 256].astype(np.float64)
        )
        * source.steps[..., None]
        * steps[group, :, None]
        for group, source in enumerate(sources)
    )
    actual, work = receive(sources, w, steps, deferred=True, reduction=reduction)
    np.testing.assert_array_equal(actual, independent_inverse(products))
    assert work["k_fp32_additions"] == 16 * 4 * 128
    assert work["k_integer_additions"] == 0
    assert work["source_scale_products"] == 2 * 16 * 4 * 128
    expected_weight_products = (2 if reduction == "fully-scaled" else 1) * 16 * 4 * 128
    assert work["weight_scale_products"] == expected_weight_products


def test_offline_low_observer_sees_read_only_core_products_without_changing_receiver():
    sources, w, steps = problem()
    original, old_work = receive(sources, w, steps, deferred=False)
    calls = []

    def observe(source, dots, outputs):
        assert source.dtype == np.int8 and dots.dtype == np.int32
        assert outputs == 128
        assert not source.flags.writeable and not dots.flags.writeable
        assert np.all(np.abs(dots.astype(np.int64)) <= 256 * 128 * 127)
        calls.append(dots.size)

    observed, work = receive(sources, w, steps, deferred=False, observe_low=observe)
    np.testing.assert_array_equal(original.view(np.uint32), observed.view(np.uint32))
    assert old_work == work
    assert len(calls) == 32 and sum(calls) == work["independent_dot_words_checked"]
