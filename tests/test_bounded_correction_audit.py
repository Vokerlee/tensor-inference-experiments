"""Independent reconstruction detects masks and exact-output corruption."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from bounded_correction_audit import bf16_round, check_mask, check_witness, masks, quantize, witness_expected
from bounded_temporal_correction import plan, prepare_weights, select
from exact_temporal_winograd import prepare as full
from two_tap_temporal import prepare as five
from temporal_source_screen import encode_source


def test_numpy_containing_scales_match_boundaries_and_bf16_native_rounding():
    values = np.array([0, 127, 127.5, 128, -128, 254, 255, .0001], dtype=np.float32)
    source = np.broadcast_to(values, (4, 2, 8)).copy()
    actual, exponent = quantize(source, 8)
    codes, scales = encode_source(torch.from_numpy(source), 8)
    assert np.array_equal(actual, codes.numpy()) and np.array_equal(exponent, scales.numpy())
    random = np.random.default_rng(42).standard_normal(4096).astype(np.float32)
    assert bf16_round(random).tobytes() == torch.from_numpy(random).bfloat16().float().numpy().tobytes()


@pytest.mark.parametrize('cap', [1, 2, 4, 8])
def test_independent_masks_cover_zero_reuse_exponent_spread_and_sparse_exceptions(cap):
    generator = torch.Generator().manual_seed(7981)
    codes = torch.randint(-100, 101, (4, 21, 512), generator=generator, dtype=torch.int8)
    codes[:, :6] = torch.tensor([20, 30, 41, 50], dtype=torch.int8)[:, None, None]
    codes[1:3, :6, 0] = 100
    codes[:, 6:8] = 0
    codes[1, 8] = codes[0, 8]
    exponents = torch.zeros(4, 21, 2, dtype=torch.int32)
    exponents[:, 10:] = torch.randint(-2, 2, (4, 11, 2), generator=generator, dtype=torch.int32)
    kernel = torch.randint(-31, 32, (3, 512, 13), generator=generator, dtype=torch.int8)
    scale = torch.zeros(2, 13, dtype=torch.int32)
    weights = prepare_weights(full(kernel, scale), five(kernel, scale))
    source = plan(codes, exponents)
    expected = masks(codes.numpy(), exponents.numpy(), kernel.numpy(), cap)
    for group in range(2):
        selected, candidate, baseline = select(source, weights, group, cap=cap)
        for key, value in (('selected', selected), ('candidate', candidate), ('baseline', baseline)):
            check_mask(value.numpy(), expected[key][:, group])
    check_mask(source.exceptions.numpy(), expected['exceptions'])
    check_mask(source.work.numpy(), expected['sparse-work'])
    corrupt = expected['selected'].copy()
    corrupt[0, 0] = ~corrupt[0, 0]
    with pytest.raises(ValueError, match='mask differs'):
        check_mask(corrupt, expected['selected'])


def test_integer_witness_rejects_small_output_and_signed_zero_corruption():
    codes = np.full((4, 1, 256), 20, dtype=np.int8)
    exponent = np.zeros((4, 1, 1), dtype=np.int32)
    kernel = np.ones((3, 256, 7), dtype=np.int8)
    scale = np.zeros((1, 7), dtype=np.int32)
    expected = witness_expected(codes, exponent, kernel, scale)
    payload = {'source_codes': codes, 'source_exponents': exponent, 'weight_codes': kernel,
               'weight_exponents': scale, **{key: expected.copy() for key in ('actual', 'direct', 'integer_reference')}}
    check_witness(payload)
    payload['actual'][0, 0, 0] += 1
    with pytest.raises(ValueError, match='output differs'):
        check_witness(payload)
    kernel.fill(0)
    zero = witness_expected(codes, exponent, kernel, scale)
    payload.update({key: zero.copy() for key in ('actual', 'direct', 'integer_reference')})
    payload['actual'][0, 0, 0] = -0.0
    with pytest.raises(ValueError, match='output differs'):
        check_witness(payload)
