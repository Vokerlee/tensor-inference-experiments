"""Wrong temporal work and image conversion must not pass a plausible PSNR."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_wan_temporal import audit_calls, video_images


def test_video_conversion_matches_native_bf16_operations():
    raw = np.linspace(-1.1, 1.1, 90, dtype=np.float32).reshape(1, 3, 2, 3, 5)
    values = torch.from_numpy(raw).bfloat16()
    expected = (values * .5 + .5).clamp(0, 1).float().numpy().transpose(0, 2, 3, 4, 1)
    np.testing.assert_array_equal(video_images(raw), expected)


def test_audit_rejects_dense_count_with_claimed_fast_groups():
    original = {"temporal_candidate": True, "layer": "conv", "input_shape": [1, 3, 2, 3, 5],
                "cache_shape": None, "output_shape": [1, 7, 2, 3, 5]}
    row = {**original, "K": 256, "N": 128, "activation_bits": 6, "force_direct": False,
           "reference_zero_products_not_elided": True, "activation_groups_observed": 60,
           "paired_output_frames": 2, "unpaired_output_frames": 0,
           "fast_rows_k_n_groups": 5, "direct_rows_k_n_groups": 10,
           "integer_partial_vectors": 80}
    report = {"settings": {"force_direct": False}}
    case = {"case": "a6-w7", "calls": [row]}
    audit_calls(report, case, {"calls": [original]})
    row["integer_partial_vectors"] = 90
    with pytest.raises(ValueError, match="work"):
        audit_calls(report, case, {"calls": [original]})
