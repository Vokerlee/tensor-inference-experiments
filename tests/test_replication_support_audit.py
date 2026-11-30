"""Independent support recomputation rejects plausible corrupted statistics."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_replication_support import examples, probe
from report_replication_support import audit_case


def test_independent_transform_and_recorded_support_are_verified():
    stats, arrays = probe(examples()["explicit"], origin=-1)
    row = {"case": "explicit", **stats}
    assert audit_case(row, arrays)["all_zero_groups_encoded"] == 92
    with pytest.raises(ValueError, match="lost_structural"):
        audit_case({**row, "lost_structural_zero_groups_encoded": 0}, arrays)
    arrays["floating_coefficients"][0, 0, 0] += 1
    with pytest.raises(ValueError, match="transform"):
        audit_case(row, arrays)
