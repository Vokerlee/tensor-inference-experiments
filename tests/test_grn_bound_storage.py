"""Actual source-code identity and fair scale substitution in counted controls."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_grn_bound_storage import check


def test_native_like_positive_tail_source_is_narrowed_without_offset_correction():
    x = np.tile(np.linspace(-0.171875, 5, 384, dtype=np.float32), (3, 1))
    record, arrays = check(x, 5, -0.171875)
    assert record["codes_byte_identical"]
    assert record["narrowed_valid_values"] == 3 * 128
    assert record["narrowed_groups"] == 3
    assert record["bounded_payload_and_metadata_bytes"] == 3 * (160 + 64) + 12 + 12 + 5
    assert record["count_only_code_controls"]["scale_bytes"] == 12
    assert arrays["diagnostic_widths"].tolist() == [[5, 4]] * 3


def test_unknown_or_contradicted_source_contract_cannot_silently_discard_signs():
    x = np.full((2, 256), -1, np.float32)
    with pytest.raises(ValueError, match="violates"):
        check(x, 5, -0.171875)
    record, _ = check(x, 5, None)
    assert record["narrowed_groups"] == 0
