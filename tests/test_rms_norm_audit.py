"""Independent RMS evidence checks reject altered means, flags and bindings."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rms_norm_audit import (
    FORWARD_SHA256,
    coefficient,
    lower_from_mean,
    recorded_budget,
    verify_native_row_domain,
)


def evidence():
    source = (
        torch.randn(4, 128, generator=torch.Generator().manual_seed(773))
        .bfloat16()
        .float()
    )
    mean = source.square().mean(-1).numpy()
    valid = np.ones(4, dtype=bool)
    lower = lower_from_mean(mean, valid, 128)
    row = {
        "producer_forward_sha256": FORWARD_SHA256,
        "producer_source_version_checked": True,
        "producer_source_shape": [1, 4, 128],
        "output_shape": [1, 4, 128],
    }
    return source.numpy(), row, dict(rms_mean=mean, rms_lower=lower, rms_valid=valid)


def test_source_replay_confirms_the_saved_bound_instead_of_trusting_flags():
    source, row, arrays = evidence()
    exact = verify_native_row_domain(
        source, arrays["rms_mean"], arrays["rms_valid"], 128
    )
    lower, valid = recorded_budget(row, arrays, 4, 128)
    assert np.all(lower.astype(np.float64) <= exact) and valid.all()


@pytest.mark.parametrize(
    "change", ["lower", "mean", "valid", "version", "shape", "fingerprint", "missing"]
)
def test_changed_producer_evidence_is_rejected(change):
    _, row, arrays = evidence()
    if change in ("lower", "mean"):
        arrays["rms_" + change][0] *= 2
    elif change == "valid":
        arrays["rms_valid"][0] = False
    elif change == "version":
        row["producer_source_version_checked"] = False
    elif change == "shape":
        row["producer_source_shape"] = [4, 128]
    elif change == "fingerprint":
        row["producer_forward_sha256"] = "bad"
    else:
        del arrays["rms_mean"]
    with pytest.raises(ValueError):
        recorded_budget(row, arrays, 4, 128)


def test_native_domain_rejects_an_underflowing_row_claimed_as_valid():
    source = np.array([[2**-80, 0]], dtype=np.float32)
    with pytest.raises(ValueError, match="domain flags"):
        verify_native_row_domain(
            source, np.zeros(1, dtype=np.float32), np.ones(1, dtype=bool), 2
        )
