"""Native product gates against independent INT64 coordinate products."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from f4_integer_receiver import prepare, replay
from one_sided_post_precision import encode_limit
from quadratic_winograd import scheme


@pytest.mark.parametrize("method", ["classic-f4", "quadratic-f4"])
@pytest.mark.parametrize("channels,outputs", [(32, 7), (129, 129), (257, 7)])
def test_native_dots_full_words_and_tails_against_wide_integer_control(
    method, channels, outputs
):
    torch.set_num_threads(2)
    rng = np.random.default_rng(channels)
    patches = (
        torch.from_numpy(rng.standard_normal((2, channels, 6, 6), dtype=np.float32))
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
    prepared = prepare(weight, method=method)
    actual = replay(patches, prepared)
    maps = scheme(method)
    source = (
        (maps.input @ torch.from_numpy(patches) @ maps.input.t())
        .permute(2, 3, 0, 1)
        .flatten(0, 1)
        .contiguous()
        .numpy()
    )
    raw = np.zeros((maps.rank**2, 2, outputs), np.float32)
    predicted = macs = 0
    for start in range(0, channels, 256):
        width = min(256, channels - start)
        for p in range(maps.rank**2):
            q = encode_limit(source[p, :, start : start + width], 127)
            for panel in range(0, outputs, 128):
                b = prepared.banks[start, panel, p]
                integer = q.codes.astype(np.int64) @ b.codes.astype(np.int64).T
                assert np.abs(integer).max() <= 127**2 * width
                value = integer.astype(np.float32) * q.steps[:, None]
                value *= b.steps[None, :]
                raw[p, :, panel : panel + 128] += value
                active = np.any(q.codes != 0, axis=-1) & np.any(b.codes)
                predicted += int(active.sum())
                macs += int(active.sum()) * width * len(b.codes)
    spatial = raw.reshape(maps.rank, maps.rank, 2, outputs).transpose(2, 3, 0, 1)
    expected = (maps.output @ torch.from_numpy(spatial) @ maps.output.t()).numpy()
    np.testing.assert_array_equal(
        actual.output.view(np.uint32), expected.view(np.uint32)
    )
    assert (
        actual.work["issued_vectors"]
        == actual.work["fixed_return_vectors"]
        == predicted
    )
    assert actual.work["valid_macs"] == macs
    assert actual.work["retained_plane_bytes"] == 4 * (maps.rank**2 + 16) * 2 * min(
        128, outputs
    )
    assert (
        actual.work["peak_oracle_encoded_source_bytes"]
        >= actual.work["encoded_source_payload_bytes"]
    )
    assert actual.work["policy_matrix_products"] == 0
    assert (
        actual.work["scalar_scale_multiplies"]
        >= actual.work["modeled_supported_scale_multiplies"]
    )


def test_zero_state_and_invalid_contracts_are_explicit():
    x = np.zeros((1, 32, 6, 6), np.float32)
    w = np.zeros((7, 32, 3, 3), np.float32)
    p = prepare(w)
    r = replay(x, p)
    assert r.work["issued_vectors"] == 0 and r.work["scalar_scale_multiplies"] > 0
    np.testing.assert_array_equal(r.output.view(np.uint32), 0)
    with pytest.raises(ValueError):
        replay(x, p, mode="bf16")
    with pytest.raises(ValueError):
        replay(x, p, forced_flags=np.ones(1, bool))
