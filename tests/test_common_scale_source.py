"""Header certificates, lossy source bounds and exact selected lowering."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common_scale_source import evaluate, prepare
from exact_temporal_winograd import prepare as prepare_weights
from temporal_source_screen import aligned_source


@pytest.mark.parametrize("spread", [0, 1, 2])
def test_common_source_certificate_and_source_error_bound(spread):
    generator = torch.Generator().manual_seed(852)
    codes = torch.randint(-127, 128, (4, 17, 512), generator=generator, dtype=torch.int8)
    exponents = torch.randint(-7, 2, (4, 17, 2), generator=generator, dtype=torch.int32)
    exponents[:, :5] = 0
    source = prepare(codes, exponents, maximum_spread=spread)
    assert source.recoded.abs().max() <= 63
    _, transformed, eligible, _, _ = aligned_source(source.recoded, source.common_exponents)
    assert eligible.all() and transformed.abs().max() <= 126
    original = torch.ldexp(codes.double().reshape(4, 17, 2, 256), exponents[..., None])
    recoded = torch.ldexp(source.recoded.double().reshape(4, 17, 2, 256),
                         source.common_exponents[..., None])
    envelope = torch.ldexp(source.magnitude.double(), exponents)
    bound = (2 ** spread) * envelope / 63
    error = (original - recoded).abs().amax(-1)
    assert source.eligible.any()
    assert (error[:, source.eligible] < bound[:, source.eligible]).all()


def test_every_magnitude_header_boundary_and_zero_frames():
    codes = torch.arange(128, dtype=torch.int8)[None, :, None].expand(4, -1, 256).clone()
    codes[0] = 0
    exponent = torch.zeros(4, 128, 1, dtype=torch.int32)
    source = prepare(codes, exponent, maximum_spread=0)
    assert source.recoded.abs().max() <= 63
    assert not source.eligible[0]
    assert torch.equal(source.common_exponents[1, 64:127], torch.ones(63, 1, dtype=torch.int32))
    assert source.common_exponents[1, 127] == 2
    bad = source.magnitude.clone()
    bad[1, 1] = 0
    with pytest.raises(ValueError, match="magnitude"):
        prepare(codes, exponent, magnitude=bad)


def test_permission_mask_and_prepared_eligibility_keep_int8_fallback():
    generator = torch.Generator().manual_seed(53)
    codes = torch.randint(-127, 128, (4, 13, 512), generator=generator, dtype=torch.int8)
    exponent = torch.zeros(4, 13, 2, dtype=torch.int32)
    exponent[3, ::2] = 8
    source = prepare(codes, exponent)
    weight_codes = torch.randint(-31, 32, (3, 512, 7), generator=generator, dtype=torch.int8)
    weight_codes[:, 256:] = 127
    weights = prepare_weights(weight_codes, torch.zeros(2, 7, dtype=torch.int32))
    actual, stats = evaluate(source, weights)
    direct, control = evaluate(source, weights, force_direct=True)
    torch.testing.assert_close(actual, direct, rtol=0, atol=0)
    assert 0 < stats["selected_precision_row_k_groups"]["common7-fast"] < 26
    assert stats["issued_partial_vectors"] < control["issued_partial_vectors"]


def test_nearest_boundary_avoids_a_whole_extra_bit_for_one_extreme_code():
    codes = torch.arange(-127, 128, dtype=torch.int8)
    codes = torch.cat((codes, torch.zeros(1, dtype=torch.int8)))[None, None].expand(4, 1, -1)
    exponents = torch.zeros(4, 1, 1, dtype=torch.int32)
    containing = prepare(codes, exponents)
    nearest = prepare(codes, exponents, boundary_policy="nearest")
    assert (containing.common_exponents == 2).all()
    assert (nearest.common_exponents == 1).all()
    assert nearest.recoded.abs().max() == 63
    restored = torch.ldexp(nearest.recoded.float(), nearest.common_exponents[..., 0, None])
    assert (restored - codes.float()).abs().max() <= 1
    assert aligned_source(nearest.recoded, nearest.common_exponents)[2].all()
    weights = prepare_weights(torch.ones(3, 256, 7, dtype=torch.int8),
                              torch.zeros(1, 7, dtype=torch.int32))
    actual, _ = evaluate(nearest, weights)
    direct, _ = evaluate(nearest, weights, force_direct=True)
    torch.testing.assert_close(actual, direct, rtol=0, atol=0)


@pytest.mark.parametrize("spread", [0, 1, 2])
def test_nearest_header_source_envelope_bound_including_halfway_endpoint(spread):
    generator = torch.Generator().manual_seed(1583)
    codes = torch.randint(-127, 128, (4, 19, 512), generator=generator, dtype=torch.int8)
    exponent = torch.randint(-spread, 1, (4, 19, 2), generator=generator, dtype=torch.int32)
    source = prepare(codes, exponent, maximum_spread=spread, boundary_policy="nearest")
    assert source.eligible.all()
    original = torch.ldexp(codes.double().reshape(4, 19, 2, 256), exponent[..., None])
    recoded = torch.ldexp(source.recoded.double().reshape(4, 19, 2, 256),
                         source.common_exponents[..., None])
    error = (original - recoded).abs().amax(-1)
    envelope = torch.ldexp(source.magnitude.double(), exponent)
    assert (error < (2 ** spread) * envelope / 63.5).all()
