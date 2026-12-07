from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_f2_header_cache import CohortHeaders
from common_k_precision import encode


def test_exact_header_replay_across_rounding_boundaries_and_zero_rows():
    rng = np.random.default_rng(42)
    values = rng.normal(size=(16, 256)).astype(np.float32)
    values[0] = 0
    values[1] = np.float32(0.5)
    values[2] = np.tile(
        np.array(
            [
                0.5,
                np.nextafter(np.float32(0.5), np.float32(0)),
                np.nextafter(np.float32(0.5), np.float32(1)),
                127.5,
            ],
            np.float32,
        ),
        64,
    )
    expected = encode(values[:, None, :], mode="zero-point8")
    headers = CohortHeaders(1, 1)
    headers.observe(values, tuple(range(16)), 0, 0)
    for _ in range(3):
        actual = headers.reencode(values, tuple(range(16)), 0, 0)
        np.testing.assert_array_equal(actual.codes, expected.codes)
        np.testing.assert_array_equal(
            actual.steps.view(np.uint32), expected.steps.view(np.uint32)
        )
        np.testing.assert_array_equal(actual.centers, expected.centers)
    step, center = headers.receiver(0, 0, 0)
    assert step == expected.steps[0, 0] and center == expected.centers[0, 0]
    result = headers.finish()
    assert result["observed_values"] == 4096 and result["header_write_bytes"] == 96
    assert (
        result["encoder_header_read_bytes"] == 288
        and result["receiver_header_read_bytes"] == 6
    )
    with pytest.raises(ValueError):
        headers.receiver(0, 0, 0)


def test_missing_duplicate_and_fresh_cohort_headers():
    first = CohortHeaders(1, 1)
    second = CohortHeaders(1, 1)
    values = np.zeros((1, 256), np.float32)
    with pytest.raises(ValueError, match="uninitialized"):
        first.reencode(values, (0,), 0, 0)
    first.observe(values, (0,), 0, 0)
    with pytest.raises(ValueError, match="once"):
        first.observe(values, (0,), 0, 0)
    with pytest.raises(ValueError, match="uninitialized"):
        second.receiver(0, 0, 0)
    with pytest.raises(ValueError, match="all first-visit"):
        first.finish()
    with pytest.raises(ValueError):
        first.observe(values, (0, 0), 0, 0)
