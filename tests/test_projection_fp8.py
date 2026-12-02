"""Check actual E4M3 conversion against an independently enumerated code table."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from projection_fp8 import encode_source, prepare_weight, quantize


def positive_values():
    codes = np.arange(127)
    exponent, mantissa = codes // 8, codes % 8
    values = np.where(
        exponent == 0, mantissa * 2.0**-9, (1 + mantissa / 8) * 2.0 ** (exponent - 7)
    )
    return codes, values


def independent_round(values):
    codes, positive = positive_values()
    values = np.asarray(values, dtype=np.float64)
    error = np.abs(np.abs(values)[..., None] - positive)
    best = error.min(axis=-1, keepdims=True)
    # At a tie, an even least-significant mantissa bit wins.
    rank = np.where(error == best, (codes % 2) * 256 + codes, 10000)
    chosen = rank.argmin(axis=-1)
    return np.copysign(positive[chosen], values)


def test_exhaustive_positive_codes_and_midpoint_ties_match_independent_table():
    _, values = positive_values()
    midpoints = (values[:-1] + values[1:]) / 2
    probes = np.concatenate([values, midpoints, -values, -midpoints, [448, -448]])
    source = torch.tensor(probes).float()[None]
    actual, scale, active = quantize(source)
    assert scale.item() == 1 and active.item()
    assert np.array_equal(actual.float().numpy()[0], independent_round(probes))


@pytest.mark.parametrize("group", [32, 128, 256])
def test_current_source_scales_zero_groups_and_k_tails(group):
    source = torch.arange(3 * 257).reshape(3, 257).remainder(47).float() / 19
    source[1] = 0
    restored, scales, active = encode_source(source, group=group)
    assert restored.shape == source.shape
    assert not active[1].any() and torch.equal(scales[1], torch.ones_like(scales[1]))
    for row in range(len(source)):
        for g, left in enumerate(range(0, 257, group)):
            part = source[row, left : left + group].numpy()
            scale = scales[row, g].item()
            assert np.max(np.abs(part)) <= 448 * scale
            assert np.array_equal(
                restored[row, left : left + group].float().numpy(),
                independent_round(part / scale) * scale,
            )


def test_weight_tile_scales_and_both_axis_tails_match_independent_tiles():
    weight = torch.arange(129 * 257).reshape(129, 257).remainder(87).float() / 23
    restored, scales, _ = prepare_weight(weight)
    assert restored.shape == weight.shape and scales.shape == (2, 2)
    for ni, left in enumerate(range(0, 129, 128)):
        for ki, start in enumerate(range(0, 257, 256)):
            part = weight[left : left + 128, start : start + 256].numpy()
            scale = scales[ni, ki].item()
            assert np.array_equal(
                restored[left : left + 128, start : start + 256].float().numpy(),
                independent_round(part / scale) * scale,
            )


def test_nonfinite_and_nonrepresentable_storage_domains_are_rejected():
    with pytest.raises(ValueError):
        quantize(torch.tensor([[float("nan")]]))
    with pytest.raises(ValueError):
        quantize(torch.tensor([[torch.finfo(torch.float32).tiny]]))
