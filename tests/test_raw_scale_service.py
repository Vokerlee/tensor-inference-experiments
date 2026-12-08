"""Conservation, bounded buffering and declared VPU bottlenecks."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from raw_scale_service import simulate


@pytest.mark.parametrize("m,columns", [(4, 2), (16, 4), (64, 16)])
def test_vpu_width_and_queue_capacity_are_charged(m, columns):
    for capacity in (1, 4, 16):
        serial, parallel, wider = [simulate(m, columns, r, capacity) for r in (1, 2, 4)]
        for result in (serial, parallel, wider):
            assert result["array_vectors"] == 4 * m * columns
            assert result["fixed_returns"] == 3 * m * columns
            assert result["vector_multiplies"] == 5 * m * columns
            assert 0 < result["peak_fifo_slots"] <= capacity
            assert result["raw_reads"] == result["raw_writes"] == 2 * m * columns
            assert result["scale_reads"] == result["scale_writes"] == m * columns
        assert serial["abstract_ticks"] >= 5 * m * columns + m
        if capacity == 1:
            assert serial["array_backpressure_ticks"] > 0
        assert serial["abstract_ticks"] > serial["array_vectors"]
        assert (
            parallel["abstract_ticks"] == wider["abstract_ticks"] == 4 * m * columns + 1
        )
        assert (
            parallel["array_backpressure_ticks"]
            == wider["array_backpressure_ticks"]
            == 0
        )


def test_more_buffering_is_explicit_memory_and_not_a_free_vpu():
    small, large = [simulate(64, 16, 1, capacity) for capacity in (1, 16)]
    assert small["fifo_fixed_fp32_bytes"] == 512
    assert large["fifo_fixed_fp32_bytes"] == 8192
    assert large["abstract_ticks"] < small["abstract_ticks"]
    assert large["abstract_ticks"] > large["array_vectors"]
    with pytest.raises(ValueError):
        simulate(0, 2, 1, 1)
    with pytest.raises(ValueError):
        simulate(4, 2, 0, 1)
