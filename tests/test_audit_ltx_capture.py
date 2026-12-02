"""Independent local-convolution envelope rejects numerical inconsistencies."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_ltx_capture import reference_check


def test_integer_convolution_and_bias_have_zero_reference_error():
    row = dict(tile=[2, 4, 4], output_dtype="torch.bfloat16")
    data = dict(
        patches=np.ones((2, 1, 4, 6, 6), np.float32),
        weight=np.stack(
            [np.ones((1, 3, 3, 3), np.float32), -np.ones((1, 3, 3, 3), np.float32)]
        ),
        bias=np.array([1, -1], np.float32),
        native_regions=np.empty((2, 2, 2, 4, 4), np.float32),
    )
    data["native_regions"][:, 0] = 28
    data["native_regions"][:, 1] = -28
    result = reference_check(row, data)
    assert result["reference_values"] == 128
    assert result["maximum_absolute_reference_error"] == 0
    data["native_regions"][0, 0, 0, 0, 0] += 4
    with pytest.raises(ValueError, match="inconsistent"):
        reference_check(row, data)
