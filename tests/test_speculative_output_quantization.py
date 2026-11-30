"""Independent boundary checks and causal finite-buffer replay contracts."""

import math
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from speculative_output_quantization import Timing, bin_guard, encode, exponent, simulate


@pytest.mark.parametrize("bits", [4, 8])
def test_constant_threshold_guard_matches_exhaustive_independent_bin_search(bits):
    generator = torch.Generator().manual_seed(733)
    limit = (1 << (bits - 1)) - 1
    for power in range(-12, 13):
        vector = torch.randn(128, generator=generator) * 2.**power
        maximum = max(abs(float(x)) for x in vector)
        expected = next(e for e in range(-160, 129) if maximum <= limit * 2.**e)
        assert exponent(vector, bits) == expected
        for predicted in (expected - 1, expected, expected + 1):
            assert bin_guard(vector, predicted, bits) == (predicted == expected)


def test_lower_boundary_too_wide_scale_rejected_even_without_clipping():
    vector = torch.tensor([63.5, 1., -1.])
    assert exponent(vector) == -1
    assert not bin_guard(vector, 0)
    assert not torch.equal(encode(vector, 0), encode(vector, -1))
    above = torch.nextafter(vector[:1], torch.tensor([math.inf]))
    assert exponent(above) == 0 and bin_guard(above, 0)


def test_zero_and_fp32_extremes_have_finite_exact_threshold_contract():
    assert exponent(torch.zeros(128)) == 0
    assert bin_guard(torch.zeros(128), 0)
    assert not bin_guard(torch.zeros(128), -1)
    for value in (torch.finfo(torch.float32).max, 2.**-149, -2.**-149):
        vector = torch.tensor([value])
        e = exponent(vector)
        assert bin_guard(vector, e)
        assert encode(vector, e).abs().item() <= 127


def test_predictions_use_retired_state_and_raw_capacity_causes_real_stalls():
    values = torch.full((8, 128), 8.)  # canonical exponent -3
    timing = Timing(raw_capacity=2)
    speculative, report = simulate(values, ["a"] * 8, timing)
    baseline, base_report = simulate(values, ["a"] * 8, timing, speculative=False)
    torch.testing.assert_close(speculative, baseline, rtol=0, atol=0)
    assert [r["predicted"] for r in report["records"][:3]] == [0, 0, -3]
    assert report["records"][2]["arrival"] >= report["records"][0]["retire"]
    assert report["stall_cycles"] > 0 and base_report["stall_cycles"] > 0
    assert report["peak_raw_vectors"] == 2
    assert report["quantizer_vector_passes"] == 10


def test_changing_ranges_and_streams_preserve_baseline_with_replay():
    generator = torch.Generator().manual_seed(739)
    values = torch.randn(80, 128, generator=generator)
    values *= 2.**torch.tensor([(-12 if i % 3 else 10) for i in range(80)])[:, None]
    streams = [str(i % 4) for i in range(80)]
    result, report = simulate(values, streams, Timing(raw_capacity=12, replay_interval=3))
    expected, _ = simulate(values, streams, speculative=False)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert report["misses"] > 0
    assert report["max_reduction_vectors"] == report["misses"]
    assert report["peak_raw_payload_bytes"] == report["peak_raw_vectors"] * 512
    for record in report["records"]:
        available = [r for r in report["records"][:record["index"]]
                     if r["stream"] == record["stream"] and r["retire"] <= record["arrival"]]
        assert record["predicted"] == (available[-1]["actual"] if available else 0)


def test_invalid_finite_domain_and_timing_rejected():
    with pytest.raises(ValueError):
        Timing(raw_capacity=0)
    with pytest.raises(ValueError):
        exponent(torch.tensor([float("nan")]))
