from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from capture_ltx_contiguous import verify_anchors


def test_anchors_verify_original_cfg_batch_flattening():
    source = torch.arange(2 * 128 * 8, dtype=torch.float32).to(torch.bfloat16).reshape(2, 128, 8)
    indices = np.array([0, 85, 170, 255], dtype=np.int64)
    recorded = source.reshape(-1, 8)[indices].float().numpy()
    assert verify_anchors(source, indices, recorded)["shape"] == [4, 8]
    changed = source.clone()
    changed[1, 42, 0] = 0
    with pytest.raises(ValueError, match="differs"):
        verify_anchors(changed, indices, recorded)


def test_anchor_gate_rejects_reordered_and_out_of_range_samples():
    source = torch.arange(32, dtype=torch.float32).reshape(1, 4, 8)
    recorded = source[0, [0, 3]].numpy()
    with pytest.raises(ValueError, match="differs"):
        verify_anchors(source, np.array([3, 0]), recorded)
    with pytest.raises(ValueError, match="escape"):
        verify_anchors(source, np.array([0, 4]), recorded)
