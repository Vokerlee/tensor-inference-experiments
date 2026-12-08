"""Wide INT64 products plus independently rounded recurrent state controls."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from f4_integer_receiver import prepare, replay
from one_sided_post_precision import encode_limit
from quadratic_winograd import scheme


@pytest.mark.parametrize(
    "format,dtype",
    [("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)],
)
@pytest.mark.parametrize("channels,outputs", [(32, 7), (257, 129)])
def test_rounded_native_state_and_column_inverse_against_independent_wide_dots(
    format, dtype, channels, outputs
):
    torch.set_num_threads(2)
    rng = np.random.default_rng(channels)
    x = (
        torch.from_numpy(rng.standard_normal((2, channels, 6, 6), dtype=np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    w = (
        torch.from_numpy(
            rng.standard_normal((outputs, channels, 3, 3), dtype=np.float32)
        )
        .bfloat16()
        .float()
        .numpy()
    )
    p = prepare(w)
    maps = scheme("quadratic-f4")
    source = (
        (maps.input @ torch.from_numpy(x) @ maps.input.t())
        .permute(2, 3, 0, 1)
        .flatten(0, 1)
        .contiguous()
        .numpy()
    )
    raw = torch.zeros((49, 2, outputs), dtype=dtype)
    vectors = 0
    for start in range(0, channels, 256):
        for plane in range(49):
            q = encode_limit(source[plane, :, start : start + 256], 127)
            for panel in range(0, outputs, 128):
                b = p.banks[start, panel, plane]
                integer = q.codes.astype(np.int64) @ b.codes.astype(np.int64).T
                value = integer.astype(np.float32) * q.steps[:, None]
                value *= b.steps[None]
                raw[plane, :, panel : panel + len(b.codes)] = (
                    raw[plane, :, panel : panel + len(b.codes)].float()
                    + torch.from_numpy(value)
                ).to(dtype)
                vectors += int(np.any(q.codes != 0, axis=-1).sum()) * bool(
                    np.any(b.codes)
                )
    full = raw.float().reshape(7, 7, 2, outputs).permute(2, 3, 0, 1)
    expected = (maps.output @ full @ maps.output.t()).numpy()
    wide = replay(x, p, state_format=format, inverse_layout="legacy")
    np.testing.assert_array_equal(wide.output.view(np.uint32), expected.view(np.uint32))
    streamed = replay(x, p, state_format=format, inverse_layout="column")
    magnitude = (
        maps.output.abs().double()
        @ full.abs().double()
        @ maps.output.abs().double().t()
    ).numpy()
    assert np.all(
        np.abs(streamed.output.astype(np.float64) - expected)
        <= 32 * np.finfo(np.float32).eps * magnitude
    )
    assert (
        streamed.work["issued_vectors"]
        == streamed.work["fixed_return_vectors"]
        == vectors
    )
    assert streamed.work["peak_coordinate_accumulator_bytes"] == 49 * 2 * min(
        128, outputs
    ) * (4 if format == "fp32" else 2)
    assert streamed.work["coordinate_state_write_bytes"] == (
        (channels + 255) // 256
    ) * 49 * 2 * outputs * (4 if format == "fp32" else 2)
    assert streamed.work["column_inverse_scalar_additions"] == 154 * 2 * outputs
    assert "peak_inverse_materialized_widen_bytes" not in streamed.work
    assert streamed.work["policy_matrix_products"] == 0


def test_unsupported_policy_and_zero_native_work():
    x = np.zeros((1, 32, 6, 6), np.float32)
    p = prepare(np.zeros((7, 32, 3, 3), np.float32))
    for format in ("fp16", "bf16"):
        result = replay(x, p, state_format=format, inverse_layout="column")
        np.testing.assert_array_equal(result.output, 0)
        assert result.work["issued_vectors"] == 0
        assert result.work["coordinate_state_write_bytes"] > 0
    with pytest.raises(ValueError):
        replay(x, p, state_format="int16")
    with pytest.raises(ValueError):
        replay(x, None, inverse_layout="column")
