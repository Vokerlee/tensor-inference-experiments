"""Check causal phases against actual cached decoder execution."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from wan_temporal_support import analyze, positive_surrogate, temporal_upsample


CONFIGURATION = {
    "is_residual": True,
    "dim_mult": [1, 2, 4, 4],
    "num_res_blocks": 2,
    "temperal_downsample": [False, True, True],
}


def test_first_frame_upsampling_has_one_output_then_pairs():
    sequence = [frozenset([index]) for index in range(3)]
    actual = temporal_upsample(sequence)
    assert actual == [
        frozenset([0]),
        frozenset([0, 1]),
        frozenset([0, 1]),
        frozenset([0, 1, 2]),
        frozenset([0, 1, 2]),
    ]


def test_symbolic_reach_matches_original_cache_and_upsampling_control_flow():
    torch.set_num_threads(4)
    result = analyze(CONFIGURATION, 129)
    assert result["stages"][-1]["maximum_latent_lag"] == 38
    expected = [result["impulses"][index] for index in (0, 1, 64)]
    assert expected[2] == {
        "latent": 64,
        "first": 253,
        "last": 406,
        "count": 154,
        "output_frames": 513,
    }
    assert positive_surrogate([0, 1, 64], 129) == expected


def test_reject_other_model_families_instead_of_guessing_temporal_structure():
    configuration = {**CONFIGURATION, "is_residual": False}
    with pytest.raises(ValueError):
        analyze(configuration, 129)
