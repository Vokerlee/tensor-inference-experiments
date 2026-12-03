"""Complete receiving evidence includes independent RMS arithmetic and counters."""

import math
from pathlib import Path
import sys

from accelerate import cpu_offload
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_ltx_adaptive_projection import audit_call
from ltx_projection_context import ExecutionState, modified
from ltx_rms_statistics import SUPPORTED_FORWARD_SHA256
from test_ltx_producer_statistics_context import model_with_norms, inputs


@torch.no_grad()
def test_actual_context_records_pass_the_independent_full_call_auditor():
    model, targets = model_with_norms()
    values, temb = inputs()
    cpu_offload(model, execution_device=torch.device("cpu"))
    records = []
    with modified(
        model,
        targets,
        ExecutionState(),
        lambda row, arrays: records.append((row, arrays)),
        mode="adaptive-a8",
        granularity="row-bound",
        residual_statistics="producer-rms",
    ):
        model(values, temb)
    settings = {
        "activation_seed": 830291,
        "local_tolerance": 0.05,
        "selection_granularity": "row-bound",
        "residual_statistics": "producer-rms",
        "versioned_activation_tensors": True,
        "rms_forward_sha256": SUPPORTED_FORWARD_SHA256,
    }
    for row, arrays in records:
        windows = row["total_windows"]
        k = row["input_shape"][-1]
        low = row["low_windows"]
        row.update(
            baseline_k128_partial_vectors=windows * math.ceil(k / 128),
            proposed_k256_or_k128_partial_vectors=low * math.ceil(k / 256)
            + (windows - low) * math.ceil(k / 128),
        )
        counters, _ = audit_call(row, arrays, settings)
        assert counters["residual_norm_read_values"] == 0
        assert counters["producer_statistic_rows"] == 2
        assert counters["producer_domain_values_checked"] == 4
        arrays["rms_lower"][0] *= 2
        with pytest.raises(ValueError, match="lower arithmetic"):
            audit_call(row, arrays, settings)


def test_invalid_producer_domain_forces_fallback_even_at_zero_bound():
    import hashlib
    import numpy as np
    from rms_norm_audit import lower_from_mean

    mean = np.ones(2, dtype=np.float32)
    valid = np.array([True, False])
    lower = lower_from_mean(mean, valid, 128)
    seed = int.from_bytes(hashlib.sha256(b"31:0:p:0").digest()[:8], "little") & (
        (1 << 63) - 1
    )
    entry = {
        "input_shape": [1, 2, 1],
        "output_shape": [1, 2, 128],
        "mode": "adaptive-a8",
        "rounding": "sr16",
        "step": 0,
        "name": "p",
        "row_batch": 2,
        "selection_granularity": "row-bound",
        "low_windows": 1,
        "total_windows": 2,
        "receiving_products": 2,
        "receiving_macs": 256,
        "generated_rng_values": 512,
        "useful_rng_source_values": 1,
        "baseline_k128_partial_vectors": 2,
        "proposed_k256_or_k128_partial_vectors": 2,
        "rows_with_any_low_panel": 1,
        "rows_with_all_low_panels": 1,
        "residual_statistics": "producer-rms",
        "residual_norm_read_values": 0,
        "producer_statistic_rows": 2,
        "producer_domain_values_checked": 256,
        "producer_forward_sha256": SUPPORTED_FORWARD_SHA256,
        "producer_source_version_checked": True,
        "producer_source_shape": [1, 2, 128],
    }
    tensors = {
        "selected": valid[:, None].copy(),
        "gate": np.zeros(128, dtype=np.float32),
        "scales": np.ones((2, 1), dtype=np.float32),
        "active": np.ones((2, 1), dtype=bool),
        "bound_squared": np.zeros((2, 1)),
        "residual_panel_squared": lower.astype(np.float64)[:, None],
        "batch_seeds": np.array([seed], dtype=np.int64),
        "rms_mean": mean,
        "rms_lower": lower,
        "rms_valid": valid,
    }
    settings = {
        "activation_seed": 31,
        "local_tolerance": 0.05,
        "selection_granularity": "row-bound",
        "residual_statistics": "producer-rms",
        "versioned_activation_tensors": True,
        "rms_forward_sha256": SUPPORTED_FORWARD_SHA256,
    }
    audit_call(entry, tensors, settings)
    tensors["selected"][1, 0] = True
    with pytest.raises(ValueError, match="risk decision"):
        audit_call(entry, tensors, settings)
