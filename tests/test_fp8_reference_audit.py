"""Independent NumPy replay covers finite code values, ties and grouping tails."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fp8_reference_audit as reference
import projection_fp8 as candidate


def test_finite_code_table_and_all_midpoints_match_actual_cast_including_sign():
    levels = reference.POSITIVE
    values = np.concatenate([levels, (levels[:-1] + levels[1:]) / 2])
    values = np.concatenate([values, -values]).astype(np.float32)
    expected = torch.from_numpy(values).to(torch.float8_e4m3fn).float().numpy()
    actual = reference.round_e4m3(values)
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("group", [32, 128, 256])
def test_independent_source_and_weight_replay_match_actual_grouping(group):
    rng = np.random.default_rng(32895)
    original = torch.from_numpy(
        rng.standard_normal((129, 257)).astype(np.float32)
    ).bfloat16()
    original[1] = 0
    expected = candidate.encode_source(original, group=group)
    actual = reference.source(original.float().numpy(), group)
    for first, second in zip(actual, expected):
        converted = (
            second.float().numpy() if second.dtype == torch.bfloat16 else second.numpy()
        )
        assert first.tobytes() == converted.tobytes()
    expected = candidate.prepare_weight(original, group=group)
    actual = reference.weight(original.float().numpy(), group)
    for first, second in zip(actual, expected):
        converted = (
            second.float().numpy() if second.dtype == torch.bfloat16 else second.numpy()
        )
        assert first.tobytes() == converted.tobytes()


def test_invalid_domains_and_grouping_fail_before_replay():
    for bad in [float("nan"), float("inf"), 449.0]:
        with pytest.raises(ValueError):
            reference.round_e4m3(np.array([bad]))
    with pytest.raises(ValueError):
        reference.quantize(np.array([[np.finfo(np.float32).tiny]]))
    with pytest.raises(ValueError):
        reference.source(np.ones((2, 3)), 0)
    with pytest.raises(ValueError):
        reference.weight(np.ones((2, 3)), panel=False)
