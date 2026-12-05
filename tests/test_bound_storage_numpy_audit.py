"""Bit-field corruption, header boundaries, short planes and counted controls."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bound_storage_numpy_audit import check_case, control_counts, decode
from bounded_code_storage import pack
from probe_grn_bound_storage import check


@pytest.mark.parametrize("bits", range(2, 9))
@pytest.mark.parametrize("bound", [-0.25, None])
def test_independent_parser_handles_mixed_scale_rows_and_short_planes(bits, bound):
    q = np.tile(np.arange(384) % ((1 << (bits - 1)) - 1 + 1), (3, 1)).astype(np.int8)
    q[0] *= -1
    exponents = np.array([[-2, -2], [-1, -1], [1, 1]], np.int16)
    encoded = pack(q, exponents, bits=bits, lower_bound=bound)
    arrays = dict(
        payload=encoded.payload,
        exponents=exponents,
        plane_offsets=encoded.plane_offsets,
    )
    restored, widths = decode(arrays, q.shape, bits, bound)
    np.testing.assert_array_equal(restored, q)
    np.testing.assert_array_equal(
        widths[:, 0], [bits, bits - 1, bits - 1] if bound else [bits] * 3
    )


def fixture():
    source = np.tile(np.linspace(-0.25, 16, 384, dtype=np.float32), (3, 1))
    record, arrays = check(source, 5, -0.25)
    return source, record, arrays


def test_complete_independent_replay_and_zero_constant_control_tags():
    source, record, arrays = fixture()
    assert check_case(source, record, arrays, -0.25)["arrays_and_counters_exact"]
    codes = np.r_[np.zeros(32), np.full(32, -8), np.arange(-16, 16)].astype(np.int8)
    counts = control_counts(codes[None], 2)
    assert counts["signed_width32_bytes"] == 4 * (0 + 4 + 5) + 3 + 2
    assert counts["base_delta32_bytes"] == 4 * 5 + 6 + 2


@pytest.mark.parametrize(
    "damage", ["payload", "directory", "exponent", "counter", "diagnostic"]
)
def test_independent_replay_rejects_corrupted_evidence(damage):
    source, record, arrays = fixture()
    if damage == "payload":
        arrays["payload"][0] ^= 1
    elif damage == "directory":
        arrays["plane_offsets"][1] += 1
    elif damage == "exponent":
        arrays["exponents"][0, 0] += 1
    elif damage == "diagnostic":
        arrays["diagnostic_code_minimum"][0, 0] += 1
    else:
        record["count_only_code_controls"]["base_delta32_bytes"] += 1
    with pytest.raises((AssertionError, ValueError)):
        check_case(source, record, arrays, -0.25)
