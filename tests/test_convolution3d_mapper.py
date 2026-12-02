"""Independent complete-convolution checks for bounded patch geometry."""

from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from convolution3d_mapper import map_regions


@pytest.mark.parametrize(
    "time,padding,temporal_tile", [(1, 1, 2), (3, 0, 2), (4, 1, 2), (3, 1, 1)]
)
def test_padding_odd_time_spatial_tails_batch_coordinates_and_work(
    time, padding, temporal_tile
):
    generator = torch.Generator().manual_seed(9412)
    values = torch.randint(-3, 4, (2, 3, time, 5, 7), generator=generator).float()
    weight = torch.randint(-2, 3, (5, 3, 3, 3, 3), generator=generator).float()
    bias = torch.arange(5).float() / 4
    observed = []

    def consume(patches):
        observed.append(tuple(patches.shape))
        output = functional.conv3d(patches.double(), weight.double()).float()
        return output, dict(integer_partial_vectors=len(patches))

    actual, stats = map_regions(
        values,
        5,
        consume,
        bias,
        padding=(padding,) * 3,
        temporal_tile=temporal_tile,
        tail_consume=consume,
        tile_batch=3,
    )
    expected = (
        functional.conv3d(values.double(), weight.double(), padding=padding).float()
        + bias[None, :, None, None, None]
    )
    assert torch.equal(actual, expected)
    assert max(shape[0] for shape in observed) <= 3
    assert stats["maximum_patch_batch"] <= 3
    assert stats["integer_partial_vectors"] == sum(shape[0] for shape in observed)
    assert stats["evaluated_output_scalars"] == sum(
        shape[0] * 5 * (shape[2] - 2) * 16 for shape in observed
    )
    assert (
        stats["spatial_padded_output_scalars"]
        == stats["evaluated_output_scalars"] - actual.numel()
    )
    if temporal_tile == 2 and actual.shape[2] % 2:
        assert stats["temporal_tail_frames"] == 1 and observed[-1][2] == 3


def test_rejects_missing_temporal_tail_invalid_geometry_and_overflow():
    values = torch.ones(1, 1, 3, 3, 3)

    def consume(patches):
        return torch.zeros(len(patches), 1, patches.shape[2] - 2, 4, 4), {}

    with pytest.raises(ValueError, match="single-frame"):
        map_regions(values, 1, consume)
    for options in (
        dict(tile_batch=0),
        dict(padding=(-1, 0, 0)),
        dict(temporal_tile=3),
    ):
        with pytest.raises(ValueError):
            map_regions(values, 1, consume, **options)

    def overflow(patches):
        return torch.full((len(patches), 1, 1, 4, 4), 1e5), {}

    with pytest.raises(ValueError, match="overflows"):
        map_regions(values.half(), 1, overflow, temporal_tile=1)
