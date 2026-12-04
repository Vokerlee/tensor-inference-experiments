"""Independent GRN state audit rejects ratios even with refreshed identities."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import array_identity
from audit_grn_storage import check_call


def test_changed_normalization_ratio_cannot_hide_behind_updated_identity():
    state = np.ones((1, 1, 1, 32), dtype=np.float32)
    arrays = {
        "original_g": state.copy(),
        "changed_g": state.copy(),
        "selected_n": state / np.float32(1 + 1e-6),
    }
    record = {
        "shape": [1, 3, 5, 32],
        "array_keys": {name: name for name in arrays},
        "array_identities": {
            name: array_identity(value) for name, value in arrays.items()
        },
        "mode": "preserved",
        "used_original_statistics": True,
        "eps": 1e-6,
        "original_fp32_bytes": 15 * 32 * 4,
        "hypothetical_compact_int8_scale_bytes": 15 * (32 + 4),
        "hypothetical_padded_int8_scale_bytes": 15 * 260,
        "original_norm_state_bytes": 32 * 4,
        "grn_local_error_squared": 0,
        "grn_reference_squared_norm": 1,
    }
    assert check_call(record, arrays) == set(arrays)
    arrays["selected_n"] *= np.float32(0.9)
    record["array_identities"]["selected_n"] = array_identity(arrays["selected_n"])
    with pytest.raises(ValueError, match="ratio differs"):
        check_call(record, arrays)
