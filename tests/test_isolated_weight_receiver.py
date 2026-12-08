"""Independent scaled-coordinate oracle and incompatible-weight rejection."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from isolated_weight_receiver import IsolatedWeightScatter, prepare, replay
from packed_inverse_receiver import prepare as coarse_prepare, replay as coarse_replay
from packed_inverse_scatter import PackedInverseScatter


def scatter_reference(target, live, window, row, column, value):
    for x in range(2):
        if (x == 0 and column == 3) or (x == 1 and column == 0):
            continue
        negative = x == 1 and column >= 2
        if not live[window, row, x]:
            target[window, :, row, x] = np.float32(0) - value if negative else value
            live[window, row, x] = True
        elif negative:
            target[window, :, row, x] -= value
        else:
            target[window, :, row, x] += value


def coordinate_oracle(target, live, products, steps, weights, active):
    # Explicit wide coordinate sums; no packet/compiler/collector is consulted.
    for j in range(4):
        for m in range(16):
            if active[4 + j, m]:
                isolated = (
                    products[4 + j, m].astype(np.float32) * steps[4 + j, m]
                ) * weights[4 + j]
                for row in range(2):
                    scatter_reference(target, live, m, row, j, isolated)
            raw = (
                products[j, m] + products[8 + j, m],
                -products[8 + j, m] - products[12 + j, m],
            )
            present = (
                active[j, m] or active[8 + j, m],
                active[8 + j, m] or active[12 + j, m],
            )
            for row in range(2):
                if present[row]:
                    value = raw[row].astype(np.float32)
                    if all(present):
                        value *= steps[j, m] * weights[j]
                    else:
                        value = (value * steps[j, m]) * weights[j]
                    scatter_reference(target, live, m, row, j, value)


def test_distinct_isolated_beta_matches_wide_oracle_all_masks_and_k_groups():
    rng = np.random.default_rng(59)
    collector = IsolatedWeightScatter(groups=2, windows=16, outputs=7)
    expected = np.zeros((16, 7, 2, 2), np.float32)
    live = np.zeros((16, 2, 2), bool)
    for g in range(2):
        codes = rng.integers(-127, 128, (16, 16, 128), dtype=np.int32)
        for i in range(4):
            for m in range(16):
                if not (m & (1 << i)):
                    codes[4 * i : 4 * i + 4, m] = 0
        weight_codes = rng.integers(-127, 128, (16, 128, 7), dtype=np.int32)
        weight_codes[[6, 8]] = 0
        products = codes.astype(np.int64) @ weight_codes.astype(np.int64)
        alpha = np.full((16, 16), np.float32(0.013 + g * 0.001))
        alpha[4:8] = np.float32(0.031)
        beta = np.full((16, 7), np.float32(0.0037))
        beta[4:8] = np.float32(0.0071)
        source_active = np.any(codes, axis=-1)
        weight_active = np.any(weight_codes, axis=(1, 2))
        active = source_active & weight_active[:, None]
        collector.begin_group(
            g,
            alpha,
            beta,
            np.full((4, 16), 2, np.uint8),
            np.ones((4, 16), int),
            source_active,
            weight_active,
        )
        coordinate_oracle(expected, live, products, alpha, beta, active)
        for j in range(4):
            collector.begin_column(g, j)
            for i in range(4):
                rows = np.flatnonzero(active[4 * i + j])
                collector.accept(
                    rows, products[4 * i + j, rows].astype(np.int32), ((f"p{i}", 1),)
                )
            collector.finish_column()
    actual = collector.finish()
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("axis", ["row", "column"])
@pytest.mark.parametrize(
    "channels,outputs", [(32, 7), (64, 128), (128, 129), (256, 7), (257, 129)]
)
def test_native_packed_and_unpacked_new_weight_grid_are_word_identical(
    axis, channels, outputs
):
    torch.set_num_threads(2)
    rng = np.random.default_rng(channels)
    patches = (
        torch.from_numpy(rng.standard_normal((1, channels, 6, 6), dtype=np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    weight = (
        torch.from_numpy(
            rng.standard_normal((outputs, channels, 3, 3), dtype=np.float32)
        )
        .bfloat16()
        .float()
        .numpy()
    )
    if outputs == 129:
        weight[:128] = 0
    prepared = prepare(
        weight, rng.standard_normal(outputs, dtype=np.float32), axis=axis
    )
    expected = replay(patches, prepared, mode="isolate-fixed1", allow_packing=False)
    actual = replay(patches, prepared, mode="isolate-fixed1")
    np.testing.assert_array_equal(
        actual.output.view(np.uint32), expected.output.view(np.uint32)
    )
    assert actual.work["original_supported_vectors"] == expected.work["issued_vectors"]
    assert actual.work["issued_vectors"] <= expected.work["issued_vectors"]
    assert (
        actual.source_statistics[0]["codes"] == expected.source_statistics[0]["codes"]
    )
    assert all(
        not b.codes.flags.writeable and not b.steps.flags.writeable
        for b in prepared.banks.values()
    )
    repeated = replay(patches, prepared, mode="isolate-fixed1")
    assert repeated.work["new_weight_packet_contexts"] == 0
    np.testing.assert_array_equal(
        repeated.output.view(np.uint32), actual.output.view(np.uint32)
    )
    if channels == 128:
        assert actual.work["issued_vectors"] < expected.work["issued_vectors"]
    with pytest.raises(ValueError, match="prepared weights must share"):
        coarse_replay(patches, prepared, mode="isolate-fixed1")
    for mode in (
        "weight-axis",
        "axis-late",
        "isolate-top",
        "isolate-r4",
        "isolate-fixed2",
    ):
        with pytest.raises(ValueError, match="matching isolated weights"):
            replay(patches, prepared, mode=mode)
    coarse = coarse_prepare(weight, axis=axis)
    with pytest.raises(ValueError, match="matching isolated weights"):
        replay(patches, coarse, mode="isolate-fixed1")


@pytest.mark.parametrize(
    "bad", ["remaining-weight", "source-mode", "source-index", "legacy-collector"]
)
def test_weight_contract_cannot_be_bypassed(bad):
    beta = np.ones((16, 3), np.float32)
    beta[4:8] = 7
    modes = np.full((4, 1), 2, np.uint8)
    outliers = np.ones((4, 1), int)
    collector_type = IsolatedWeightScatter
    if bad == "remaining-weight":
        beta[8] = 2
    elif bad == "source-mode":
        modes[:] = 1
    elif bad == "source-index":
        outliers[:] = 2
    else:
        collector_type = PackedInverseScatter
    collector = collector_type(groups=1, windows=1, outputs=3)
    with pytest.raises(ValueError):
        collector.begin_group(
            0,
            np.ones((16, 1), np.float32),
            beta,
            modes,
            outliers,
            np.ones((16, 1), bool),
            np.ones(16, bool),
        )
