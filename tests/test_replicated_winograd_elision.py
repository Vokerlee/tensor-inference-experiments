"""Use actual replication-destroying quantization to test the elision guard."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from integer_winograd import IntegerWeights, multiply_encoded
from probe_replication_support import examples, probe
from replicated_winograd_elision import OMITTED, products


@pytest.mark.parametrize("block", [128, 256])
def test_replication_preserving_source_executes_nine_planes_with_identical_products(block):
    _, arrays = probe(examples()["explicit"], origin=0)
    codes = torch.from_numpy(arrays["codes"])
    # Repartition the same encoded values for either physical K size. Scales
    # are duplicated only in this test, so no fictitious per-K scale is granted.
    exponent = torch.from_numpy(arrays["exponents"]).repeat_interleave(256 // block, -1)
    generator = torch.Generator().manual_seed(307)
    weight_codes = torch.randint(-127, 128, (16, 256, 129), dtype=torch.int8, generator=generator)
    weight_codes[:, 32:] = 0
    weight_exponents = torch.randint(-8, 2, (16, 256 // block, 129), dtype=torch.int32, generator=generator)
    weights = IntegerWeights(weight_codes, weight_exponents, 32, block)
    dense = multiply_encoded(codes, exponent, weights)
    actual, stats = products(codes, exponent, weights, mode="on")
    torch.testing.assert_close(actual, dense, rtol=0, atol=0)
    assert stats["executed_planes"] == 9
    assert stats["executed_partial_vectors"] * 16 == stats["dense_partial_vectors"] * 9


def test_shifted_quantization_requires_fallback_and_forced_on_is_rejected():
    _, arrays = probe(examples()["explicit"], origin=-1)
    codes, exponent = (torch.from_numpy(arrays[name]) for name in ("codes", "exponents"))
    weights = IntegerWeights(torch.ones(16, 256, 3, dtype=torch.int8),
                             torch.zeros(16, 1, 3, dtype=torch.int32), 32, 256)
    actual, stats = products(codes, exponent, weights)
    torch.testing.assert_close(actual, multiply_encoded(codes, exponent, weights), rtol=0, atol=0)
    assert stats["executed_planes"] == 16
    assert stats["support_guard_nonzero_codes"] > 0
    with pytest.raises(ValueError, match="support contract"):
        products(codes, exponent, weights, mode="on")


def test_elision_does_not_hide_invalid_omitted_scale_or_code():
    codes = torch.zeros(16, 1, 256, dtype=torch.int8)
    exponent = torch.zeros(16, 1, 1, dtype=torch.int32)
    weights = IntegerWeights(torch.ones(16, 256, 3, dtype=torch.int8),
                             torch.zeros(16, 1, 3, dtype=torch.int32), 256, 256)
    exponent[OMITTED[0]] = 200
    with pytest.raises(ValueError, match="omitted planes"):
        products(codes, exponent, weights)
    exponent.zero_()
    codes[OMITTED[0], 0, 0] = -128
    with pytest.raises(ValueError, match="symmetric"):
        products(codes, exponent, weights)
