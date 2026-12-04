"""Independent metric corruption and packed-mask inventory controls."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_cpu_code_budget_vision import decode_mask, metric_check


def test_mask_padding_and_recorded_prediction_corruption_are_rejected():
    assert decode_mask(np.array([1], dtype=np.uint8), 3).tolist() == [
        True,
        False,
        False,
    ]
    with pytest.raises(ValueError, match="padding"):
        decode_mask(np.array([128], dtype=np.uint8), 3)
    logits = np.array([[1, 0]], dtype=np.float32)
    targets = np.array([0], dtype=np.int64)
    record = {
        "samples": 1,
        "top1_correct": 1,
        "predictions": [0],
        "top1_reference_agreement": 1,
        "logit_rmse": 0.0,
        "logit_relative_l2": 0.0,
    }
    metric_check(logits, targets, record, logits)
    record["predictions"] = [1]
    with pytest.raises(ValueError, match="label metric"):
        metric_check(logits, targets, record, logits)
