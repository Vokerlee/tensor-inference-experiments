from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from supported_winograd_schedules import DENSE, Policy, Shape, capacity, frontier
from joint_raw_winograd import audit_weight_trace, frontier as old_raw, weight_contract
from joint_producer_winograd import frontier as old_producer

NEAREST = tuple(i != 2 and j != 2 for i in range(4) for j in range(4))


@pytest.mark.parametrize("mode", ["raw-column", "raw-stream", "producer-stream"])
def test_dense_projection_preserves_legacy_inventory_and_frontier(mode):
    shape = Shape(7, 9, 512, 256)
    policy = Policy(
        frontend="column" if mode == "raw-column" else "stream", cache="mru"
    )
    old = (
        old_producer(shape, policy)
        if mode.startswith("producer")
        else old_raw(shape, policy)
    )
    new = frontier(shape, policy, mode)
    assert new["candidate_count"] == old["candidate_count"]
    assert len(new["frontier"]) == len(old["frontier"])
    for a, b in zip(new["frontier"], old["frontier"], strict=True):
        for key, value in b.items():
            assert a[key] == (
                0 if key == "frontend_integer_header_values_examined" else value
            )


@pytest.mark.parametrize(
    "mode", ["raw-column", "raw-stream", "producer-stream", "producer-column"]
)
def test_known_support_reduces_weights_and_products_but_not_inverse_retirements(mode):
    shape = Shape(8, 8, 128, 128)
    policy = Policy(
        frontend="column" if mode == "raw-column" else "stream", cache="mru"
    )
    dense = frontier(shape, policy, mode)["frontier"][0]
    row = frontier(shape, policy, mode, active_planes=NEAREST)["frontier"][0]
    assert row["weight_fetches"] == row["array_context_activations"] == 9
    assert dense["weight_fetches"] == 16
    assert row["active_coordinate_rows"] == 9 * 16
    assert row["synthetic_zero_retirement_vectors"] == 7 * 16
    assert row["coordinate_retirement_fp32_bytes"] == 16 * 16 * 512
    assert row["receiver_float_additions"] == dense["receiver_float_additions"]
    audit_weight_trace(row, policy, weight_contract(shape, policy))


def test_integer_column_memory_and_rw_are_charged_at_equal_budgets():
    shape = Shape(64, 64, 1024, 1024)
    policy = Policy(frontend="stream", cache="mru")
    plain, fixed, _ = capacity(
        shape, 64, 324, policy, "producer-stream", NEAREST, 2 * 1024**2, 0, True
    )
    columns, retained, _ = capacity(
        shape, 64, 324, policy, "producer-column", NEAREST, 2 * 1024**2, 0, True
    )
    assert retained["producer_column_cache"] == 8 * 64 * 256
    assert retained["transform_scratch"] == fixed["transform_scratch"] // 2
    assert columns <= plain
    p = frontier(Shape(8, 8, 128, 128), policy, "producer-column")["frontier"][0]
    assert p["frontend_retained_write_bytes"] == 16 * 16 * 128 * 2
    assert p["frontend_retained_read_bytes"] == 32 * 16 * 128 * 2
    assert p["frontend_source_value_reads"] == 32 * 16 * 128


def test_empty_or_mismatched_configuration_is_rejected():
    shape = Shape(4, 4, 128, 128)
    with pytest.raises(ValueError):
        frontier(shape, Policy(cache="mru"), "producer-column")
    with pytest.raises(ValueError):
        frontier(
            shape,
            Policy(frontend="stream", cache="mru"),
            "producer-stream",
            active_planes=(False,) * 16,
        )


@pytest.mark.parametrize(
    "mode", ["raw-column", "producer-column", "raw-stream", "producer-stream"]
)
def test_declared_zero_elision_has_explicit_conservative_and_pruned_work(mode):
    p = Policy(frontend="column" if mode == "raw-column" else "stream", cache="mru")
    row = frontier(
        Shape(8, 8, 128, 128),
        p,
        mode,
        active_planes=NEAREST,
        elide_inactive_frontend=True,
    )["frontier"][0]
    factor = 21 if mode.endswith("column") else 27
    source = 24 if mode.endswith("column") else 36
    assert row["frontend_scalar_additions"] == factor * 16 * 128
    assert row["frontend_source_value_reads"] == source * 16 * 128
    assert row["synthetic_zero_retirement_vectors"] == 7 * 16
    if mode == "producer-column":
        assert row["frontend_retained_values_written"] == 12 * 16 * 128
        assert row["frontend_retained_values_read"] == 18 * 16 * 128


@pytest.mark.parametrize(
    "mode", ["raw-column", "raw-stream", "producer-stream", "producer-column"]
)
@pytest.mark.parametrize("pruned", [False, True])
def test_independent_lifted_audit_rejects_unpaid_state_and_inactive_work(mode, pruned):
    from copy import deepcopy
    from supported_winograd_audit import audit_row

    p = Policy(frontend="column" if mode == "raw-column" else "stream", cache="mru")
    profile = frontier(
        Shape(7, 9, 512, 256),
        p,
        mode,
        active_planes=NEAREST,
        elide_inactive_frontend=pruned,
    )
    for row in profile["frontier"]:
        row["weight_replay"] = audit_weight_trace(
            row, p, weight_contract(Shape(7, 9, 512, 256), p)
        )
        audit_row(profile, row)
        for key in (
            "synthetic_zero_retirement_fp32_bytes",
            "frontend_retained_write_bytes",
            "array_program_code_bytes",
        ):
            changed = deepcopy(row)
            changed[key] += 1
            with pytest.raises(AssertionError):
                audit_row(profile, changed)
        if mode == "producer-column":
            changed = deepcopy(row)
            changed["arguments"].pop("producer_column_cache")
            with pytest.raises(AssertionError):
                audit_row(profile, changed)


@pytest.mark.parametrize(
    "mode", ["raw-column", "raw-stream", "producer-stream", "producer-column"]
)
def test_audit_covers_real_capacity_pressure_and_repeated_weight_fetches(mode):
    from supported_winograd_audit import audit_row

    p = Policy(frontend="column" if mode == "raw-column" else "stream", cache="mru")
    shape = Shape(9, 11, 512, 256)
    profile = frontier(
        shape,
        p,
        mode,
        active_planes=NEAREST,
        argument_budget=98304,
        elide_inactive_frontend=True,
    )
    assert profile["frontier"]
    for row in profile["frontier"]:
        row["weight_replay"] = audit_weight_trace(row, p, weight_contract(shape, p))
        audit_row(profile, row)
        assert row["cache_slots"] < row["distinct_contexts_per_phase"]
