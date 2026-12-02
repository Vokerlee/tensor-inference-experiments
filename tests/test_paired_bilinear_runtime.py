"""Routing must execute selected products only and preserve forced controls."""

from math import ceil
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import encoded_block_products
import paired_bilinear_runtime as runtime
from bilinear_filter_reference import evaluate as flat_reference
from scaled_winograd import convolution as convolve_f2, prepare as prepare_f2
from symbolic_fourier_46 import sfc4_46


def inputs(channels=17, outputs=7):
    generator = torch.Generator().manual_seed(62721)
    return (
        torch.randn(3, channels, 6, 6, generator=generator),
        torch.randn(outputs, channels, 3, 3, generator=generator),
    )


@pytest.mark.parametrize("family", ["f2", "sfc46"])
def test_forced_common_region_controls_match_existing_implementations(family):
    patches, weight = inputs()
    prepared = runtime.prepare(weight, family=family, observer_format=None)
    actual, stats, decisions = runtime.evaluate(
        patches, {family: prepared}, mode=family
    )
    if family == "f2":
        expected, _ = convolve_f2(
            patches,
            prepare_f2(weight, format="linear", tile=2),
            format="linear",
            padding=0,
            tile_batch=5,
        )
    else:
        expected, _ = flat_reference(patches, weight, sfc4_46())
    assert torch.equal(actual, expected)
    assert stats["integer_partial_vectors"] == (64 if family == "f2" else 46) * 3
    assert stats["observer"] == {}
    assert stats["materialized_fractional_residual_bytes"] == 0
    assert bool(decisions["selected_sfc46"].all()) == (family == "sfc46")


@pytest.mark.parametrize(
    "format",
    [
        "fp32",
        "pot",
        "dyadic3",
        "int8-r12",
        "int8-r16",
        "int12-r12",
        "ipot8-r12",
        "ipot12-r12",
    ],
)
def test_auto_output_is_exactly_its_selected_forced_outputs(format):
    patches, weight = inputs()
    families = {
        name: runtime.prepare(weight, family=name, observer_format=format)
        for name in ("f2", "sfc46")
    }
    actual, _, decisions = runtime.evaluate(patches, families)
    f2, _, _ = runtime.evaluate(patches, families, mode="f2")
    sfc, _, _ = runtime.evaluate(patches, families, mode="sfc46")
    expected = torch.where(decisions["selected_sfc46"][:, None, None, None], sfc, f2)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("family", ["f2", "sfc46"])
def test_fractional_observer_reuses_exact_source_code_and_scale_control(family):
    patches, weight = inputs(257, 129)
    plain = runtime.prepare(weight, family=family, observer_format=None)
    integer = runtime.prepare(weight, family=family, observer_format="int8-r12")
    a, b = runtime.encode_source(patches, plain), runtime.encode_source(
        patches, integer
    )
    assert torch.equal(a.codes, b.codes) and torch.equal(a.scales, b.scales)
    assert a.fractional_residual is None
    assert b.fractional_residual.dtype == torch.int8
    assert b.fractional_residual.long().abs().max() <= 64
    _, stats, _ = runtime.evaluate(patches, {family: integer}, mode=family)
    # Forced controls use no observer even if an observer was prepared.
    assert stats["observer"] == {}


def test_mixed_mask_issues_only_the_selected_receiving_products(monkeypatch):
    patches, weight = inputs(257, 129)
    families = {name: runtime.prepare(weight, family=name) for name in ("f2", "sfc46")}
    monkeypatch.setattr(
        runtime, "choose", lambda b, c, margin: torch.tensor([True, False, True])
    )
    dense = encoded_block_products.product
    issued = []

    def spy(lhs, rhs):
        issued.append(lhs.shape[0] * lhs.shape[1] * ceil(rhs.shape[-1] / 128))
        return dense(lhs, rhs)

    monkeypatch.setattr(encoded_block_products, "product", spy)
    _, stats, _ = runtime.evaluate(patches, families)
    assert sum(issued) == (46 * 2 + 64 * 1) * 2 * 2
    assert stats["integer_partial_vectors"] == sum(issued)
    assert len(issued) == 4  # Two K groups for each nonempty selected family.


def test_nonfinite_or_negative_estimate_falls_back_to_f2():
    baseline = torch.tensor([1.0, float("nan"), 2.0, -1.0, 0.0])
    candidate = torch.tensor([0.5, 0.0, float("inf"), 0.0, 0.0])
    assert runtime.choose(baseline, candidate, 1).tolist() == [
        True,
        False,
        False,
        False,
        True,
    ]
    with pytest.raises(ValueError):
        runtime.choose(baseline, candidate, float("nan"))
