"""FP32 continuation: independent grids, extreme bit patterns and BF16 losses."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from continuation_codec import encode, quantize, recode


def direct(values, bits, block):
    """Independent NumPy FP64 containment followed by one nearest-even rounding."""
    grouped = values.double().numpy().reshape(len(values), -1, block)
    maximum = np.max(np.abs(grouped), axis=-1)
    fraction, exponent = np.frexp(maximum / ((1 << (bits - 1)) - 1))
    exponent -= fraction == 0.5
    exponent = np.where(maximum > 0, exponent, 0).astype(np.int32)
    codes = np.rint(np.ldexp(grouped, -exponent[..., None])).astype(np.int8)
    return codes.reshape(values.shape), exponent


@pytest.mark.parametrize("bits", range(2, 9))
def test_random_finite_fp32_patterns_regroup_on_independent_grids(bits):
    rng = np.random.default_rng(20261205)
    patterns = rng.integers(0, 2**32, 262144, dtype=np.uint32)
    # Clear all exponent bits only for nonfinite patterns; retain their sign/mantissa.
    bad = patterns & 0x7F800000 == 0x7F800000
    patterns[bad] &= np.uint32(0x807FFFFF)
    values = torch.from_numpy(patterns.view(np.float32).reshape(-1, 512).copy())
    values[0] = 0
    cells = encode(values, group=128, header_format="fp32")
    codes, exponents = quantize(cells, bits, block=256)
    wanted, wanted_exponents = direct(values, bits, 256)
    np.testing.assert_array_equal(exponents.numpy(), wanted_exponents)
    np.testing.assert_array_equal(codes.numpy(), wanted)
    assert (
        cells.payload_bytes
        == values.numel() + values.numel() // 8 + values.numel() // 128 * 4
    )


def test_fp32_extremes_and_midpoint_neighbors_at_every_coarser_shift():
    values = np.array(
        [0, -0.0, np.finfo(np.float32).tiny, np.finfo(np.float32).max], np.float32
    )
    values = np.concatenate(
        (values, -values, np.arange(1, 4096, dtype=np.uint32).view(np.float32))
    )
    midpoints = np.arange(-126.5, 127, 1, dtype=np.float32)
    neighbors = np.stack(
        (np.nextafter(midpoints, -np.inf), midpoints, np.nextafter(midpoints, np.inf)),
        axis=-1,
    ).ravel()
    values = torch.from_numpy(np.concatenate((values, neighbors)))[:, None]
    cells = encode(values, group=1, header_format="fp32")
    fine = cells.headers.exponents(8)
    for shift in range(10):
        exponent = fine + shift
        actual = recode(cells, exponent, block=1)
        expected = np.rint(np.ldexp(values.double().numpy(), -exponent.numpy())).astype(
            np.int8
        )
        np.testing.assert_array_equal(actual.numpy(), expected)


def test_fp32_keeps_source_information_that_bf16_cast_would_lose():
    values = torch.zeros(1, 256, dtype=torch.float32)
    values[0, 0] = np.nextafter(np.float32(0.5), np.float32(1)).item()
    values[0, 127] = values[0, 255] = 127
    original, exponent = quantize(encode(values, group=128, header_format="fp32"), 8)
    cast, _ = quantize(encode(values.bfloat16(), group=128), 8)
    assert exponent.item() == 0 and original[0, 0] == 1 and cast[0, 0] == 0


@pytest.mark.parametrize(
    "dtype,header",
    [(torch.float32, "bf16"), (torch.float32, "class12"), (torch.bfloat16, "fp32")],
)
def test_dtype_and_header_contracts_cannot_silently_change_values(dtype, header):
    with pytest.raises(ValueError, match="matching BF16/FP32"):
        encode(torch.ones(1, 256, dtype=dtype), header_format=header)
