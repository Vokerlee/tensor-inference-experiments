"""Torch current statistics match NumPy, including zero and physical tails."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import projection_risk_torch as live
import stochastic_projection_risk as reference


def test_current_statistics_match_independent_numpy_contract_with_tail():
    rng = np.random.default_rng(74471)
    weight = rng.standard_normal((257, 129)) / 32
    source = torch.from_numpy(
        rng.standard_normal((3, 257)).astype(np.float32)
    ).bfloat16()
    source[1, 256] = 0
    source[2] = 0
    residual = torch.from_numpy(
        rng.standard_normal((3, 129)).astype(np.float32)
    ).bfloat16()
    gate = torch.from_numpy(rng.standard_normal(129).astype(np.float32)).bfloat16()
    geometry = reference.prepare_geometry(weight)
    actual = live.observe(
        source,
        residual,
        live.Geometry.from_numpy(geometry, "cpu"),
        live.current_gate(live.Geometry.from_numpy(geometry, "cpu"), gate),
    )
    expected_gate = reference.current_gate(geometry, gate.float().numpy())
    expected = reference.estimate(
        reference.rounding_proxy(actual.scales.numpy(), actual.active.numpy()),
        expected_gate,
    )
    np.testing.assert_allclose(
        actual.bound_squared.numpy(), expected.finite_squared, rtol=2e-14, atol=1e-14
    )
    assert not actual.bound_squared[2].any()
    assert actual.residual_squared.shape == (3, 2)
    np.testing.assert_array_equal(
        actual.accept(0.05).numpy(),
        reference.accept(expected, actual.residual_squared.numpy(), 0.05),
    )


def test_encoding_is_contained_reproducible_and_keeps_zero_tail():
    source = torch.tensor([[0.2, -0.3, 1.7], [0.0, 0.0, 0.0]], dtype=torch.bfloat16)
    scale, _ = live.source_grid(source)
    a, codes = live.encode(
        source,
        scale,
        generator=torch.Generator("cpu").manual_seed(483),
        return_codes=True,
    )
    b = live.encode(source, scale, generator=torch.Generator("cpu").manual_seed(483))
    assert torch.equal(a, b) and a.dtype == source.dtype and a.shape == source.shape
    assert codes.shape == (2, 1, 256) and codes.dtype == torch.int8
    assert not codes[1].any() and not codes[:, :, 3:].any()
    expected = ((source.float() / scale).round() * scale).bfloat16()
    assert torch.equal(live.encode(source, scale, rounding="rne"), expected)
    with pytest.raises(ValueError):
        live.encode(source, scale)


def test_live_statistics_reject_incompatible_rows():
    geometry = reference.prepare_geometry(np.eye(2))
    current = live.Geometry.from_numpy(geometry, "cpu")
    with pytest.raises(ValueError):
        live.current_gate(current, torch.ones(3))
    with pytest.raises(ValueError):
        live.observe(
            torch.ones(1, 3),
            torch.ones(1, 2),
            current,
            live.current_gate(current, torch.ones(2)),
        )
