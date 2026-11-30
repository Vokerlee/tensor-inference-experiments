"""Reject plausible-looking but noncausal or understated saved events."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_output_quantization import audit
from report_winograd import scalar_metrics
from speculative_output_quantization import Timing, simulate


def fixture():
    partials = torch.ones(1, 2, 12, 128) * 8
    flat = partials.reshape(-1, 128)
    streams = [str(i // 12) for i in range(24)]
    timing = Timing(raw_capacity=2)
    encoded, case = simulate(flat, streams, timing)
    _, baseline = simulate(flat, streams, timing, speculative=False)
    for name in ("last_retirement_cycle", "stall_cycles", "peak_raw_vectors"):
        case["baseline_" + name] = baseline[name]
    exponent = np.array([r["actual"] for r in case["records"]])
    arrays = {"partials": partials.numpy(), "encoded": encoded.numpy(), "exponents": exponent,
              "compressed_output": partials.sum(1).numpy(), "operand_output": partials.sum(1).numpy(),
              "original_output": partials.sum(1).numpy()}
    exact = scalar_metrics(arrays["operand_output"], arrays["operand_output"])
    return {"cases": [case], "compressed_vs_operand": exact, "operand_vs_original": exact}, arrays


def test_audit_rejects_future_state_and_incorrect_baseline_cost():
    report, arrays = fixture()
    assert len(audit(report, arrays)) == 1
    future = deepcopy(report)
    future["cases"][0]["records"][1]["predicted"] = -3
    with pytest.raises(ValueError, match="noncausal"):
        audit(future, arrays)
    cheap = deepcopy(report)
    cheap["cases"][0]["baseline_stall_cycles"] = 0
    with pytest.raises(ValueError, match="baseline"):
        audit(cheap, arrays)
