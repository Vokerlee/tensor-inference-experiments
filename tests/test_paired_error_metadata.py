"""Packed factors remain a nonnegative model with accounted decode storage."""

from dataclasses import replace
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_error_model import prepare, predict
from paired_error_metadata import encode_geometry, decode_geometry


@pytest.mark.parametrize("format", ["pot", "dyadic3"])
@pytest.mark.parametrize("rank", [0, 1, 2])
def test_rounded_factors_preserve_nonnegative_energy_and_actual_storage(format, rank):
    generator = torch.Generator().manual_seed(46020)
    w = torch.randn(2, 7, 5, generator=generator)
    d = torch.randn(2, 7, 5, generator=generator) * 0.01
    x = torch.randn(2, 3, 7, generator=generator)
    delta = torch.randn(2, 3, 7, generator=generator) * 0.005
    geometry = prepare(w, d, rank)
    encoded = encode_geometry(geometry, format)
    restored = decode_geometry(encoded)
    fields = 2 * rank + 3
    assert (
        encoded.metadata_bytes
        == 2 * 7 * fields * (1 if format == "pot" else 2) + 2 * fields * 2
    )
    assert restored.runtime_metadata_bytes == 2 * 7 * fields * 4
    assert restored.basis.numel() == 0
    prediction = predict(x, delta, restored)
    assert torch.isfinite(prediction.energy).all()
    assert (prediction.energy >= 0).all()
    assert prediction.work["prepared_basis_runtime_uses"] == 0


def test_unknown_factor_count_cannot_invent_a_rank():
    geometry = prepare(torch.ones(1, 2, 3), torch.zeros(1, 2, 3), 0)
    encoded = encode_geometry(geometry, "pot")
    with pytest.raises(ValueError):
        decode_geometry(replace(encoded, codes=torch.zeros(1, 2, 4, dtype=torch.int8)))
