from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_supported_axis_receiver import check_counts


@pytest.mark.parametrize("corrupt", [None, "count", "exception"])
def test_independent_counter_binding_rejects_bad_work_or_hidden_fallback(corrupt):
    planned = dict(
        panels=1,
        inverse_add_vectors=2,
        source_scale_vectors=1,
        weight_or_retirement_scale_vectors=2,
        first_assignment_vectors=4,
        leading_negation_vectors=0,
        reused_scale_vectors=1,
    )
    panel = dict(
        inverse_scalar_additions=256,
        source_scale_scalar_multiplies=128,
        weight_scale_scalar_multiplies=256,
        first_assignment_vectors=4,
        leading_negation_vectors=0,
        reused_scale_vectors=1,
        scale_exception_fallbacks=0,
    )
    if corrupt == "count":
        panel["source_scale_scalar_multiplies"] += 128
    if corrupt == "exception":
        panel["scale_exception_fallbacks"] = 1
    if corrupt:
        with pytest.raises(ValueError):
            check_counts([panel], planned)
    else:
        check_counts([panel], planned)
