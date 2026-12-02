"""Actual block hooks handle positional/keyword timesteps and remove cleanly."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sana_projection_capture import projection_hooks, row_indices


class Projection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_type = None
        self.residual_connection = False
        self.conv_point = torch.nn.Conv2d(3, 3, 1, bias=False)

    def forward(self, value):
        return self.conv_point(value)


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale_shift_table = torch.nn.Parameter(torch.zeros(6, 3))
        self.norm2 = torch.nn.Identity()
        self.ff = Projection()

    def forward(
        self, hidden_states, mask=None, encoder=None, encoder_mask=None, timestep=None
    ):
        normalized = self.norm2(hidden_states)
        projected = self.ff(normalized.reshape(1, 2, 2, 3).permute(0, 3, 1, 2))
        return projected.permute(0, 2, 3, 1).reshape(1, 4, 3)


@pytest.mark.parametrize("keyword", [False, True])
def test_hooks_preserve_rows_values_and_rng_and_are_removed(tmp_path, keyword):
    block = Block()
    hidden = torch.arange(12, dtype=torch.float32).reshape(1, 4, 3)
    timestep = torch.arange(18, dtype=torch.float32).reshape(1, 18)
    native = block(hidden, timestep=timestep)
    state = torch.random.get_rng_state()
    report = {"calls": [], "weights": []}
    with projection_hooks([block], tmp_path, report, 2, lambda: None):
        actual = (
            block(hidden, timestep=timestep)
            if keyword
            else block(hidden, None, None, None, timestep)
        )
    assert torch.equal(actual, native)
    assert torch.equal(state, torch.random.get_rng_state())
    assert (
        not block._forward_pre_hooks
        and not block.norm2._forward_pre_hooks
        and not block.ff.conv_point._forward_hooks
    )
    with np.load(tmp_path / report["calls"][0]["arrays"]) as z:
        np.testing.assert_array_equal(z["indices"], [0, 3])
        np.testing.assert_array_equal(z["skip_rows"], hidden[0, [0, 3]])
        np.testing.assert_array_equal(z["source_rows"], hidden[0, [0, 3]])
        np.testing.assert_array_equal(z["gate"], [[15, 16, 17]])
        np.testing.assert_array_equal(
            z["native_projection_rows"], native.detach()[0, [0, 3]]
        )


def test_hooks_removed_on_exception_and_sample_count_is_bounded(tmp_path):
    block = Block()
    with pytest.raises(RuntimeError):
        with projection_hooks(
            [block], tmp_path, {"calls": [], "weights": []}, 2, lambda: None
        ):
            raise RuntimeError("interrupted caller")
    assert (
        not block._forward_pre_hooks
        and not block.norm2._forward_pre_hooks
        and not block.ff.conv_point._forward_hooks
    )
    np.testing.assert_array_equal(row_indices(3, 10), [0, 1, 2])
    with pytest.raises(ValueError):
        row_indices(3, 0)
