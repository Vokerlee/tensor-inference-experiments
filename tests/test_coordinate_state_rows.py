"""Row decoding preserves typed words and charges partial vector reads."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coordinate_state import CoordinateState


@pytest.mark.parametrize(
    "format,dtype",
    [("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)],
)
def test_row_decode_matches_independent_torch_words_and_load_accounting(format, dtype):
    values = np.asarray(
        [
            [0.0, -0.0, 1.00390625, 1.01171875, 1e-40, -1e-40, 65504],
            [1.00048828125, 1.00146484375, -1e-12, 1e-12, -65504, -2, 3],
            [0.125, -0.125, 4, 5, 6, 7, 8],
        ],
        np.float32,
    )
    expected = torch.from_numpy(values).to(dtype).float().numpy()
    state = CoordinateState(2, 3, 7, format)
    encoded = torch.from_numpy(values).to(dtype)
    words = encoded.view(torch.uint16).numpy() if format == "bf16" else encoded.numpy()
    state.words[1] = words
    before = state.words.copy()
    output = np.empty((3, 7), np.float32)
    owned = state.owned_bytes
    for row in (2, 0, 1):
        state.load_row(1, row, state.scratch[row])
        output[row] = state.scratch[row]
    np.testing.assert_array_equal(output.view(np.uint32), expected.view(np.uint32))
    np.testing.assert_array_equal(state.words, before)
    assert state.owned_bytes == owned
    assert state.work["coordinate_state_read_bytes"] == state.words[1].nbytes
    assert state.work["coordinate_state_to_fp32_values"] == 21 * (format != "fp32")
    assert state.work["coordinate_state_write_bytes"] == 0
    state.load(1, output)
    assert state.work["coordinate_state_read_bytes"] == 2 * state.words[1].nbytes
    np.testing.assert_array_equal(output.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize(
    "plane,row,shape,dtype",
    [
        (-1, 0, (7,), np.float32),
        (2, 0, (7,), np.float32),
        (0, -1, (7,), np.float32),
        (0, 3, (7,), np.float32),
        (0, True, (7,), np.float32),
        (0, 0, (1, 7), np.float32),
        (0, 0, (7,), np.float16),
    ],
)
def test_invalid_row_reads_do_not_change_accounting(plane, row, shape, dtype):
    state = CoordinateState(2, 3, 7, "fp16")
    before = state.work.copy()
    with pytest.raises(ValueError):
        state.load_row(plane, row, np.empty(shape, dtype))
    assert state.work == before
