from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compatible_integer_modes import execute
from constrained_winograd_weights import G, recover_spatial
from compatible_receiver_width import certify, packet_prefix_bound


@pytest.mark.parametrize("channels", [1, 32, 256])
def test_certified_rows_pass_every_integer_prefix_and_match_wide_execution(channels):
    rng = np.random.default_rng(channels)
    q = 4 * rng.integers(-10, 11, (5, channels, 3, 3), dtype=np.int64)
    u = (G @ q @ G.T).astype(np.int8)
    x = rng.integers(-127, 128, (4, channels, 4, 4), dtype=np.int32)
    x[-1] *= 64
    certificate = certify(x)
    for mode, c in certificate["modes"].items():
        selected = x[np.array(c["safe32"])]
        assert len(selected) >= 3
        narrow = execute(selected, u, mode, accumulator_bits=32)
        wide = execute(selected, u, mode, accumulator_bits=64)
        np.testing.assert_array_equal(narrow.output, wide.output)
        assert narrow.output.dtype == np.int32 and wide.output.dtype == np.int64
        assert narrow.output.nbytes * 2 == wide.output.nbytes
        assert narrow.statistics["observed_maximum_integer_prefix"] < (1 << 31)


def test_adversarial_actual_overflow_is_rejected_by_all_modes():
    u = np.array(
        [
            [-127, 127, -127, 127],
            [127, -127, 127, -127],
            [-127, 127, -127, 127],
            [127, -127, 127, -127],
        ],
        np.int8,
    )
    w = np.broadcast_to(u, (1, 256, 4, 4)).copy()
    q = recover_spatial(w)[0, 0]
    x = np.zeros((1, 256, 4, 4), np.int32)
    x[:, :, :3, :3] = np.sign(q).astype(np.int32) * 8128
    for mode, c in certify(x)["modes"].items():
        assert c["safe32"] == [False]
        with pytest.raises(OverflowError):
            execute(x, w, mode, accumulator_bits=32)


def test_source_only_weights_bound_transforms_and_counters_fit_without_INT64():
    # Independent literal matrix controls column-sum inequalities and all
    # full-domain endpoint maxima; hardware can compare sums to constants.
    b = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], np.int64)
    rng = np.random.default_rng(9075)
    x = rng.integers(-8128, 8129, (3, 256, 4, 4), dtype=np.int32)
    r = certify(x)
    for mode, t in [
        ("direct", x),
        ("one-axis", b @ x.astype(np.int64)),
        ("winograd", b @ x.astype(np.int64) @ b.T),
    ]:
        actual = np.abs(t).sum((1, 2, 3))
        bound = np.array(r["modes"][mode]["source_weighted_sum"])
        assert np.all(actual <= bound)
        assert packet_prefix_bound(mode) < (1 << 31)
    extreme = certify(np.full((1, 256, 4, 4), 8128, np.int32))
    for mode, c in extreme["modes"].items():
        assert c["source_weighted_sum"][0] < (
            1 << extreme["counter_full_domain_bits"][mode]
        )
