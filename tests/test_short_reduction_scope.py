"""Port ceilings, prefix-token tails and rejection of unsupported GQA shapes."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from profile_short_reduction_scope import inventory, segment_bound


def test_fp32_port_blocks_independent_parallel_outputs_even_at_short_k():
    for reduction in range(1, 257):
        assert segment_bound(reduction, 4) == 1
        for width in (1, 2):
            actual = segment_bound(reduction, width)
            feasible = [
                r
                for r in range(1, 257)
                if r * reduction <= 256 and r * 128 * width <= 512
            ]
            assert actual == max(feasible)


def test_prefix_tokens_and_packed_tail_use_observed_shapes():
    calls = [dict(q=[1, 6, 261, 64], k=[1, 6, 261, 64], v=[1, 6, 261, 64])]
    result = inventory(calls, 2 * 6 * 261 * 261 * 64)
    assert result["qk_macs"] == 6 * 261 * 261 * 64
    assert result["modes"][0]["baseline_qk_issue_rounds"] == 6 * 261 * 3
    assert result["modes"][1]["ideal_issue_ratio"] == 2
    assert result["modes"][2]["ideal_issue_ratio"] < 4
    assert result["modes"][0]["mac_proportional_whole_model_speed_ceiling"] == 1
    with pytest.raises(ValueError):
        inventory(calls, 1)
    with pytest.raises(ValueError):
        inventory([dict(q=[1, 6, 261, 64], k=[1, 2, 261, 64], v=[1, 2, 261, 64])], 1)


def test_unsupported_dimensions_are_rejected():
    for reduction, width in ((0, 1), (257, 1), (64, 3)):
        with pytest.raises(ValueError):
            segment_bound(reduction, width)
