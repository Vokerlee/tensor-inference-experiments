"""Known signed Karatsuba alternatives, wide product proof and shared scales."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coherent_pair_quantization import encode
from coherent46_receiver import prepare, replay


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("guard", ["fixed-half", "sum-aware"])
def test_signed_karatsuba_codes_reconstruct_independent_wide_complex_dots(sign, guard):
    rng = np.random.default_rng(2166)
    x = (
        rng.standard_normal((16, 256), dtype=np.float32)
        + 1j * rng.standard_normal((16, 256), dtype=np.float32)
    ).astype(np.complex64)
    x[:4].imag = x[:4].real
    x[4:8].imag = -x[4:8].real
    w = (
        rng.standard_normal((7, 256), dtype=np.float32)
        + 1j * rng.standard_normal((7, 256), dtype=np.float32)
    ).astype(np.complex64)
    a, b = encode(x, guard, sign=sign), encode(w, guard, sign=sign)
    ar, ai, asum = [c.astype(np.int64) for c in a.codes]
    br, bi, bsum = [c.astype(np.int64).T for c in b.codes]
    np.testing.assert_array_equal(asum, ar + sign * ai)
    p0, p1, p2 = ar @ br, ai @ bi, asum @ bsum
    observed = p2 - p0 - p1 if sign == 1 else p0 + p1 - p2
    np.testing.assert_array_equal(observed, ar @ bi + ai @ br)
    assert all(np.abs(c.astype(np.int16)).max() <= 127 for c in (*a.codes, *b.codes))
    assert np.abs(observed).max() < 2**24


def test_native_minus_form_matches_conjugate_encoded_wide_reference():
    rng = np.random.default_rng(2167)
    torch.set_num_threads(2)
    x = (
        torch.from_numpy(rng.standard_normal((2, 257, 6, 6), dtype=np.float32) * 0.125)
        .bfloat16()
        .float()
        .numpy()
    )
    w = (
        torch.from_numpy(
            rng.standard_normal((129, 257, 3, 3), dtype=np.float32) * 0.125
        )
        .bfloat16()
        .float()
        .numpy()
    )
    bank = prepare(w, weight_guard="sum-aware", sign=-1)
    old = replay(
        x,
        bank,
        source_guard="sum-aware",
        state_format="fp16",
        inverse_layout="packed-column",
    )
    new = replay(
        x,
        bank,
        source_guard="sum-aware",
        state_format="fp16",
        inverse_layout="ordered-column-rows",
    )
    np.testing.assert_array_equal(
        old.output.view(np.uint32), new.output.view(np.uint32)
    )
    assert old.source_statistics == new.source_statistics
    assert all(g["karatsuba_sign"] == -1 for g in new.source_statistics)
    with pytest.raises(ValueError):
        replay(x, bank, reconstruct_equal_rows=True)


@pytest.mark.parametrize("sign", [0, True, 1.0, 2])
def test_invalid_signs_reject(sign):
    with pytest.raises(ValueError):
        encode(np.ones((1, 1), np.complex64), "sum-aware", sign=sign)
