from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_mixed_inverse import audit_panel


@pytest.mark.parametrize(
    "bad", [None, "converted_values", "integer_additions", "fp32_additions"]
)
def test_literal_operation_counts_and_corruptions(bad):
    integer = dict(
        groups=2,
        windows=3,
        outputs=7,
        converted_values=168,
        integer_additions=1008,
        fp32_additions=84,
    )
    mixed = dict(
        converted_values=336,
        integer_additions=672,
        fp32_additions=420,
        early_converted_values=672,
        state=dict(integer_partial_bytes=168, fp32_ordered_sum_bytes=336),
    )
    if bad is None:
        audit_panel(integer, mixed)
    else:
        mixed[bad] += 1
        with pytest.raises(AssertionError):
            audit_panel(integer, mixed)
