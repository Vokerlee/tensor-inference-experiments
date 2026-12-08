from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from integer_observer_lut import fields, logical_contents, observe128, observe_rows
from integer_packet_budget import observe


def test_all_codes_match_reference_and_keep_signed_clipping():
    q = np.arange(-127, 128, dtype=np.int16)
    packets = np.broadcast_to(q[:, None, None], (255, 1, 128)).astype(np.int8)
    np.testing.assert_array_equal(observe128(packets), observe(packets))
    np.testing.assert_array_equal(fields(q), observe(packets)[:, 0] // 32)
    assert fields(np.array([-127, 127])).tolist() == [
        [16129, 1, 1],
        [16129, 225, 9],
    ]


@pytest.mark.parametrize("channels", [1, 31, 128, 129, 255, 256, 257, 384])
def test_valid_tail_sums_equal_old_zero_padded_cells(channels):
    rng = np.random.default_rng(channels)
    codes = rng.integers(-127, 128, size=(3, channels), dtype=np.int8)
    padded = np.pad(codes, ((0, 0), (0, (-channels) % 256)))
    groups = padded.shape[1] // 256
    old = observe(padded.reshape(-1, 1, 128)).reshape(3, groups, 8, 3).sum(2)
    np.testing.assert_array_equal(observe_rows(codes), old)


@pytest.mark.parametrize("codes", [np.array([-128]), np.array([128]), np.array([0.0])])
def test_invalid_code_domain_rejects(codes):
    with pytest.raises(ValueError):
        fields(codes)


def test_group_bounds_and_readonly_logical_table_inventory():
    table = fields(np.arange(-127, 128))
    assert [(int(value) * 256).bit_length() for value in table.max(0)] == [22, 16, 12]
    contents = logical_contents()
    assert (
        sum(
            a * b
            for a, b in zip(contents["entries"], contents["value_bits"], strict=True)
        )
        == 1980
    )
    for bad in (np.array([], dtype=np.int8), np.zeros((1, 1, 1), np.int8)):
        with pytest.raises(ValueError):
            observe_rows(bad)
    with pytest.raises(ValueError):
        observe128(np.zeros((1, 1, 256), np.int8))
