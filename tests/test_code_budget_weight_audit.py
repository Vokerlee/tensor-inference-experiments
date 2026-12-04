"""Independent weight audit rejects altered codes and nonminimal scales."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import array_identity
from audit_code_budget_weights import check_vector


def fixture():
    source = np.array([[127, 1]], dtype=np.float32)
    codes = np.zeros((1, 1, 256), dtype=np.int8)
    codes[0, 0, :2] = [127, 1]
    steps = np.ones((1, 1), dtype=np.float32)
    record = {
        key + "_identity": array_identity(value)
        for key, value in (
            ("original", source),
            ("codes", codes),
            ("steps", steps),
            ("reconstructed", source),
        )
    }
    record.update(shape=[1, 2], padded_code_bytes=256, fp32_scale_bytes=4)
    return source, codes, steps, record


def test_independent_weight_audit_checks_codes_padding_and_scale():
    source, codes, steps, record = fixture()
    assert check_vector(source, codes, steps, record)["squared_error"] == 0
    codes[0, 0, 255] = 1
    with pytest.raises(ValueError):
        check_vector(source, codes, steps, record)
    codes[0, 0, 255] = 0
    steps[:] = np.nextafter(np.float32(1), np.float32(np.inf))
    with pytest.raises(ValueError):
        check_vector(source, codes, steps, record)
