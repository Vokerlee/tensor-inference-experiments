"""Reject omitted traffic/tags, false capacity and altered numerical work."""

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_ordered_column_replay import check_work
from audit_ordered_column_storage import check_row
from convolution_residency import Contract
from ordered_column_storage import footprint, maximum_cohort, spatial_accesses
from typed_convolution_storage import ResultLayout


def example():
    layout, contract = ResultLayout("complex46", "fp16"), Contract(2097152, 2097152)
    r = maximum_cohort(layout, 257, 129, 128, 4, contract)
    return dict(
        case="coherent46-ordered-fp16",
        channels=257,
        outputs=129,
        regions=128,
        slots=4,
        contract=asdict(contract),
        cohort_regions=r,
        inventory=footprint(layout, 257, 129, r, 4, contract),
        next_cohort_inventory=footprint(layout, 257, 129, r + 1, 4, contract),
        execution_order="panel,column,K,orbit,piece,row",
        spatial_logical_accesses=spatial_accesses(128, 129),
    )


@pytest.mark.parametrize(
    "mutation", ["tag", "caller", "spatial", "next", "order", "nonmaximal"]
)
def test_false_column_capacity_or_free_spatial_work_rejects(mutation):
    row = example()
    assert check_row(row)
    if mutation == "tag":
        row["inventory"]["result"]["state_version_reservation_bytes"] //= 3
    elif mutation == "caller":
        row["inventory"]["result"]["output_copy_bytes"] = 0
    elif mutation == "spatial":
        row["spatial_logical_accesses"]["spatial_partial_read_bytes"] = 0
    elif mutation == "next":
        row["next_cohort_inventory"] = None
    elif mutation == "order":
        row["execution_order"] = "panel,K,orbit,piece,row"
    else:
        row["cohort_regions"] -= 1
        layout, contract = (
            ResultLayout("complex46", "fp16"),
            Contract(**row["contract"]),
        )
        row["inventory"] = footprint(
            layout, 257, 129, row["cohort_regions"], 4, contract
        )
        row["next_cohort_inventory"] = footprint(
            layout, 257, 129, row["cohort_regions"] + 1, 4, contract
        )
    with pytest.raises(ValueError):
        check_row(row)


def test_numerical_audit_allows_only_explicit_peak_changes():
    old = dict(
        coordinate_state_initialization_bytes=72,
        fixed_return_vectors=46,
        peak_coordinate_owned_bytes=76,
    )
    new = deepcopy(old)
    new["peak_coordinate_owned_bytes"] = 28
    check_work(old, new)
    for key in ("coordinate_state_initialization_bytes", "fixed_return_vectors"):
        changed = {**new, key: new[key] - 1}
        with pytest.raises(ValueError):
            check_work(old, changed)
