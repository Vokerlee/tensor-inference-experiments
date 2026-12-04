"""Direct fine/coarse RNE identity, actual byte costs and declared query limits."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_ltx_source_storage import step_for
from linear_pair_storage import GROUPS, base_table, decode, encode


def direct(source, group, width):
    cells = source.reshape(len(source), -1, group)
    maximum = np.max(np.abs(cells), axis=-1)
    steps = np.array(
        [step_for(float(v), "linear", width) for v in maximum.ravel()], dtype=np.float32
    ).reshape(maximum.shape)
    codes = np.rint(cells / steps[..., None]).astype(np.int8).reshape(source.shape)
    return codes, steps


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize("width", range(2, 8))
def test_random_exact_direct_codes_and_bf16_headers(group, width):
    rng = np.random.default_rng(42)
    raw = rng.integers(0x0200, 0x7F80, (2, 512), dtype=np.uint32)
    raw |= rng.integers(0, 2, raw.shape, dtype=np.uint32) << 15
    source = (raw << 16).view(np.float32)
    packed = encode(source, group=group, coarse_width=width)
    assert packed.maxima.dtype == np.uint16
    assert packed.payload_bytes == source.size * 9 // 8 + 2 * source.size // group
    for query in (width, 8):
        codes, steps = decode(packed, width=query)
        expected, expected_steps = direct(source, group, query)
        assert codes.tobytes() == expected.tobytes()
        assert steps.tobytes() == expected_steps.tobytes()


@pytest.mark.parametrize("width", range(2, 8))
def test_fp32_neighbors_of_quantizer_boundaries(width):
    # FP32, not just BF16: straddling a fine or coarse midpoint is precisely
    # where retaining only the fine integer can lose the second query.
    for maximum in (
        np.float32(2**-119),
        np.nextafter(np.float32(127 * np.finfo(np.float32).tiny), np.float32(0)),
        np.float32(1),
        np.float32(127),
        np.finfo(np.float32).max,
    ):
        candidates = []
        for query in (8, width):
            limit = 2 ** (query - 1) - 1
            step = step_for(float(maximum), "linear", query)
            center = np.clip(
                (np.arange(-limit, limit, dtype=np.float64) + 0.5) * float(step),
                -float(maximum),
                float(maximum),
            ).astype(np.float32)
            candidates.extend(
                (
                    center,
                    np.nextafter(center, np.float32(-np.inf)),
                    np.nextafter(center, np.float32(np.inf)),
                )
            )
        values = np.concatenate(candidates)
        values = values[np.isfinite(values) & (np.abs(values) <= maximum)]
        source = np.zeros((len(values), 32), dtype=np.float32)
        source[:, 0], source[:, -1] = values, maximum
        packed = encode(source, group=32, coarse_width=width)
        for query in (width, 8):
            actual, step = decode(packed, width=query)
            expected, expected_step = direct(source, 32, query)
            assert actual.tobytes() == expected.tobytes()
            assert step.tobytes() == expected_step.tobytes()


def test_general_fp32_header_zeros_and_explicit_rejections():
    source = np.zeros((2, 32), dtype=np.float32)
    source[0, 0] = np.nextafter(np.float32(1), np.float32(np.inf))
    packed = encode(source, group=32)
    assert packed.maxima.dtype == np.float32 and packed.payload_bytes == 72 + 8
    for width in (4, 8):
        assert decode(packed, width=width)[0][1].tolist() == [0] * 32
    for width in (3, 8.0, True):
        with pytest.raises(ValueError):
            decode(packed, width=width)
    source[:] = np.float32(2**-126)
    with pytest.raises(ValueError, match="fallback"):
        encode(source, group=32)
    source[0, 0] = np.nan
    with pytest.raises(ValueError):
        encode(source, group=32)
    bad = packed.payload.copy()
    bad[0, 0, 0] = 128
    with pytest.raises(ValueError, match="-128"):
        decode(replace(packed, payload=bad), width=8)


def test_one_fine_integer_requires_different_coarse_codes():
    source = np.zeros((2, 32), dtype=np.float32)
    source[:, 0], source[:, -1] = [9.0625, 9.125], 127
    packed = encode(source, group=32, coarse_width=4)
    assert decode(packed, width=8)[0][:, 0].tolist() == [9, 9]
    assert decode(packed, width=4)[0][:, 0].tolist() == [0, 1]
