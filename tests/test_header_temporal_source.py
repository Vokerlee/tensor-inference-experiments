"""Header certificates reproduce independent raw-source rounding and products."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from continuation_codec import encode
from exact_temporal_winograd import prepare as prepare_weights
from header_temporal_source import evaluate, materialize, plan
from temporal_source_screen import aligned_source
from winograd_input_encoding import scale_exponents


@pytest.mark.parametrize("group", [32, 256])
@pytest.mark.parametrize("spread", [0, 1, 2])
def test_header_certificate_and_independent_raw_source_rounding(group, spread):
    generator = torch.Generator().manual_seed(20261201)
    values = torch.randn(4, 17, 512, generator=generator).bfloat16()
    values[0, :3] = 0
    values[2, 4] *= 64
    cells = encode(values, group=group, header_format="class12")
    source_plan = plan(cells.headers, group=group, maximum_spread=spread)
    w = torch.randint(-20, 21, (3, 512, 7), generator=generator, dtype=torch.int8)
    w[:, 256:, 0] = 127  # Some prepared K/N groups must retain direct A8.
    weights = prepare_weights(w, torch.zeros(2, 7, dtype=torch.int32))
    codes, exponent, selected = materialize(cells, source_plan, weights)
    raw = values.double().reshape(4, 17, 2, 256)
    amax = raw.abs().amax(-1)
    e8 = scale_exponents(amax, 8)
    e7 = scale_exponents(amax, 7)
    active = amax > 0
    common = torch.where(active, e7, -1000).amax(0)
    expected_exponent = torch.where(selected[None], common[None], e8)
    assert torch.equal(exponent, expected_exponent)
    expected_codes = (raw / torch.ldexp(torch.ones_like(raw), exponent[..., None])).round().to(torch.int8)
    assert torch.equal(codes, expected_codes.reshape_as(codes))
    assert 0 < int(selected.sum()) < selected.numel()
    eligible, direct, fast = aligned_source(codes, exponent)[2:]
    assert eligible[selected].all()
    assert (fast[selected] < direct[selected]).all()
    assert (codes.reshape(4, 17, 2, 256).int().abs().amax((0, 3))[selected] <= 63).all()


def test_selected_transform_matches_identical_codes_direct_product():
    generator = torch.Generator().manual_seed(907)
    cells = encode(torch.randn(4, 11, 256, generator=generator).bfloat16(), header_format="class12")
    source_plan = plan(cells.headers, group=32)
    weights = prepare_weights(torch.randint(-15, 16, (3, 256, 9), generator=generator, dtype=torch.int8),
                              torch.zeros(1, 9, dtype=torch.int32))
    actual, stats = evaluate(cells, source_plan, weights)
    direct, control = evaluate(cells, source_plan, weights, force_direct=True)
    torch.testing.assert_close(actual, direct, rtol=0, atol=0)
    assert stats["issued_partial_vectors"] < control["issued_partial_vectors"]
