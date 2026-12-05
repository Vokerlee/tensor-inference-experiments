from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compatible_integer_modes import execute, pack_basis, unpack_basis
from constrained_winograd_weights import (
    G,
    containing_steps,
    recover_spatial,
    round_filters,
)


@pytest.mark.parametrize(
    "channels,outputs,limit", [(1, 1, 127), (7, 129, 8128), (256, 3, 8128)]
)
def test_three_integer_modes_match_direct_exactly_including_tails(
    channels, outputs, limit
):
    rng = np.random.default_rng(channels)
    w = rng.normal(size=(outputs * channels, 3, 3)).astype(np.float32)
    steps = containing_steps(np.abs(G @ w.astype(np.float64) @ G.T).max((1, 2)))
    u = round_filters(w, steps).transformed.reshape(outputs, channels, 4, 4)
    q = recover_spatial(u)
    x = rng.integers(-limit, limit + 1, size=(2, channels, 4, 4), dtype=np.int32)
    reference = np.zeros((2, outputs, 2, 2), np.int64)
    for p in range(2):
        for r in range(2):
            reference[:, :, p, r] = np.einsum(
                "mcij,ocij->mo", x[:, :, p : p + 3, r : r + 3].astype(np.int64), q
            )
    for mode in ("direct", "one-axis", "winograd"):
        actual = execute(x, u, mode)
        np.testing.assert_array_equal(actual.output, reference)
        assert (
            actual.statistics["issued_lhs_padded_bytes"]
            == 256 * actual.statistics["issued_vectors"]
        )
    np.testing.assert_array_equal(unpack_basis(pack_basis(u)), u)


def test_large_prefix_requires_an_explicit_wider_receiver():
    u = np.array(
        [
            [-127, 127, -127, 127],
            [127, -127, 127, -127],
            [-127, 127, -127, 127],
            [127, -127, 127, -127],
        ],
        np.int8,
    )
    weights = np.broadcast_to(u, (1, 256, 4, 4)).copy()
    q = recover_spatial(weights)[0, 0]
    x = np.zeros((1, 256, 4, 4), np.int32)
    x[:, :, :3, :3] = np.sign(q).astype(np.int32) * 8128
    for mode in ("direct", "one-axis", "winograd"):
        assert execute(x, weights, mode).output[0, 0, 0, 0] == 4228120576
        with pytest.raises(OverflowError):
            execute(x, weights, mode, accumulator_bits=32)


def test_zero_gating_and_invalid_basis_are_explicit():
    x = np.zeros((2, 7, 4, 4), np.int32)
    u = np.zeros((3, 7, 4, 4), np.int8)
    for mode in ("direct", "one-axis", "winograd"):
        result = execute(x, u, mode, accumulator_bits=32)
        assert not result.output.any() and result.statistics["issued_vectors"] == 0
    invalid = np.zeros((1, 3, 3), np.int8)
    invalid[0, 0] = [127, -127, 127]
    with pytest.raises(ValueError):
        unpack_basis(invalid)


def test_frozen_patch_assembly_and_bias_match_spatial_positions():
    from probe_compatible_integer_modes import prepare_weights, replay

    patches = np.arange(1, 73, dtype=np.float32).reshape(2, 1, 6, 6)
    weights = np.arange(1, 19, dtype=np.float32).reshape(2, 1, 3, 3)
    bias = np.array([0.5, -0.5], np.float32)
    _, q, steps, _ = prepare_weights(weights)
    expected = np.empty((2, 2, 4, 4), np.float32)
    for p in range(4):
        for r in range(4):
            value = np.einsum(
                "mcij,ocij->mo",
                patches[:, :, p : p + 3, r : r + 3].astype(np.float64),
                q,
            )
            expected[:, :, p, r] = value.astype(np.float32) * steps[None] + bias[None]
    outputs, groups, statistics = replay(patches, weights, bias)
    assert statistics["source_values_changed_by_alignment"] == 0
    assert len(groups) == 1
    for output in outputs.values():
        np.testing.assert_array_equal(output, expected)


@pytest.mark.parametrize("channels", [1, 32, 128, 256])
def test_packed_taps_keep_integer_scale_and_remove_short_dense_packet_padding(channels):
    rng = np.random.default_rng(channels)
    weights = rng.normal(size=(2 * channels, 3, 3)).astype(np.float32)
    steps = containing_steps(np.abs(G @ weights.astype(np.float64) @ G.T).max((1, 2)))
    u = round_filters(weights, steps).transformed.reshape(2, channels, 4, 4)
    source = rng.integers(-127, 128, size=(2, channels, 4, 4), dtype=np.int32)
    for mode in ("direct", "one-axis"):
        packed = execute(source, u, mode, pack_taps=True)
        old = execute(source, u, mode, pack_taps=False)
        np.testing.assert_array_equal(packed.output, old.output)
        assert packed.statistics["issued_vectors"] <= old.statistics["issued_vectors"]
        if channels <= 32:
            assert (
                packed.statistics["issued_vectors"] < old.statistics["issued_vectors"]
            )
