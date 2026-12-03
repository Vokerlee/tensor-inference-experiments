"""Observe an unchanged real RMSNorm; reject stale and unversioned statistics."""

from pathlib import Path
import sys

from diffusers.models.normalization import RMSNorm
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ltx_rms_statistics import observe


def source():
    return torch.randn(
        2, 3, 128, generator=torch.Generator().manual_seed(5517)
    ).bfloat16()


def test_original_norm_executes_once_and_output_bytes_are_preserved():
    values = source()
    module = RMSNorm(128, elementwise_affine=False, eps=1e-6)
    expected = module(values)
    calls = []

    def forward(x):
        calls.append(x)
        return module(x)

    actual, record = observe(module, values, forward=forward)
    assert len(calls) == 1 and calls[0] is values
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    statistic = record.consume(values)
    assert statistic.lower.shape == (6,) and statistic.valid.all()
    norm = values.double().square().sum(-1).reshape(-1)
    assert (statistic.lower.double() <= norm).all()
    with pytest.raises(ValueError, match="already consumed"):
        record.consume(values)


@pytest.mark.parametrize("mutation", ["source", "mean", "lower", "valid"])
def test_source_and_statistic_mutations_invalidate_the_observation(mutation):
    values = source()
    _, record = observe(RMSNorm(128, eps=1e-6, elementwise_affine=False), values)
    if mutation == "source":
        values.add_(1)
    elif mutation == "valid":
        record.statistic.valid.logical_not_()
    else:
        getattr(record.statistic, mutation).add_(1)
    with pytest.raises(ValueError, match="identity/version/layout changed"):
        record.consume(values)


def test_a_new_view_cannot_silently_change_the_recorded_row_mapping():
    values = source()
    _, record = observe(RMSNorm(128, eps=1e-6, elementwise_affine=False), values)
    with pytest.raises(ValueError, match="identity/version/layout changed"):
        record.consume(values.reshape(6, 128))


def test_inference_tensors_are_rejected_before_claiming_version_validation():
    with torch.inference_mode():
        values = source()
        with pytest.raises(ValueError, match="inference_mode"):
            observe(RMSNorm(128, eps=1e-6, elementwise_affine=False), values)


def test_underflowing_rows_keep_the_original_norm_but_disable_the_budget():
    values = torch.tensor([[2**-80, 0], [1, 2]], dtype=torch.bfloat16)
    module = RMSNorm(2, eps=1e-6, elementwise_affine=False)
    expected = module(values)
    actual, record = observe(module, values)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    statistic = record.consume(values)
    assert statistic.valid.tolist() == [False, True]
    assert statistic.lower[0] == 0


def test_unsupported_producer_is_not_treated_as_an_rms_observation():
    with pytest.raises(ValueError, match="unsupported RMSNorm"):
        observe(torch.nn.Identity(), source())
