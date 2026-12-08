"""Independent inventory/event audit rejects plausible but false projected gains."""

from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_packed_complex_storage import audit
from test_profile_packed_complex_storage import campaign_fixture as sample


def test_all_fields_and_maximality_pass_for_matched_fixture(tmp_path, monkeypatch):
    case, records, calls = sample(tmp_path, monkeypatch)
    assert audit(case, records, calls) == dict(layers=1, inventories=3)


@pytest.mark.parametrize(
    "kind", ["source", "prefix", "mac", "aggregate", "mode", "coverage", "cohort"]
)
def test_corruption_cannot_create_unpaid_capacity_or_work_savings(
    tmp_path, monkeypatch, kind
):
    case, records, calls = sample(tmp_path, monkeypatch)
    case = deepcopy(case)
    if kind == "source":
        case["layers"][0]["cases"]["packed-keep-prefix"]["inventory"]["argument"][
            "source_code_bytes"
        ] -= 64
    elif kind == "prefix":
        case["layers"][0]["cases"]["packed-keep-prefix"]["inventory"]["result"][
            "raw_prefix_bytes"
        ] = 0
    elif kind == "mac":
        case["layers"][0]["cases"]["packed-keep-prefix"]["events"]["valid_macs"] -= 1
    elif kind == "aggregate":
        case["totals"]["baseline"]["array_vectors"] -= 1
    elif kind == "mode":
        case["layers"][0]["selected_orbits"] = []
    elif kind == "coverage":
        case["layers"] = []
    else:
        case["layers"][0]["cases"]["baseline"]["regions_per_batch"] = 4
    with pytest.raises(ValueError):
        audit(case, records, calls)
