"""Independent virtual-source and shared-memory schedule checks."""

from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from joint_raw_winograd import Policy, Shape
from virtual_nearest_audit import audit_row
from virtual_nearest_schedules import frontier


@pytest.mark.parametrize(
    "mode,padded,source,loop",
    product(
        ("raw-stream", "raw-column", "producer-stream", "producer-column"),
        (False, True),
        ("stripe", "retained"),
        ("cohort", "panel"),
    ),
)
def test_all_reported_points_independently_audit(mode, padded, source, loop):
    p = Policy(
        source=source,
        frontend="column" if mode == "raw-column" else "stream",
        loop=loop,
        cache="mru",
    )
    report = frontier(Shape(16, 20, 128, 256), p, mode, padded_source=padded)
    assert report["frontier"]
    for row in report["frontier"]:
        audit_row(report, row)
    if mode.startswith("producer-"):
        row = report["frontier"][0]
        assert row["source_bf16_whole_layer_payload_bytes"] == 16 * 20 * 128 // 2


@pytest.mark.parametrize(
    "field", ("source_pixels", "general_source_bytes", "virtual_source_control_bytes")
)
def test_corrupt_projection_rejected(field):
    p = Policy(frontend="stream", cache="mru")
    report = frontier(Shape(16, 20, 128, 128), p, "producer-stream")
    row = deepcopy(report["frontier"][0])
    row[field] += 1
    with pytest.raises(AssertionError):
        audit_row(report, row)


def test_bad_physical_offset_rejected():
    p = Policy(frontend="stream", cache="mru")
    report = frontier(Shape(16, 20, 128, 128), p, "raw-stream")
    row = deepcopy(report["frontier"][0])
    row["arguments"]["raw_bf16_source"]["offset"] += 64
    with pytest.raises(AssertionError):
        audit_row(report, row)


@pytest.mark.parametrize(
    "mode", ("raw-stream", "raw-column", "producer-stream", "producer-column")
)
def test_capacity_pressure_uses_only_physical_two_mib(mode):
    p = Policy(frontend="column" if mode == "raw-column" else "stream", cache="mru")
    report = frontier(Shape(64, 64, 1024, 1024), p, mode)
    assert report["frontier"]
    for row in report["frontier"]:
        assert row["argument_reserved_bytes"] <= 2 * 1024**2
        audit_row(report, row)


@pytest.mark.parametrize(
    "field", ("prepass_general_source_io_bytes", "upstream_producer_scale_cells")
)
def test_whole_source_accounting_cannot_keep_expanded_counts(field):
    p = Policy(frontend="stream", cache="mru")
    report = frontier(Shape(16, 20, 128, 128), p, "producer-stream")
    row = deepcopy(report["frontier"][0])
    row[field] *= 4
    with pytest.raises(AssertionError):
        audit_row(report, row)
