from pathlib import Path
from copy import deepcopy
from dataclasses import asdict
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from winograd_stripe_lifetime import Geometry, witness
from winograd_stripe_lifetime_audit import audit


def test_stripe_fp32_fit_charges_source_reload_and_extra_receiver_arithmetic():
    late = witness(
        Geometry(8, 8, 1024, 1024, transform_bytes=2, schedule="retained-late")
    )
    wide = witness(
        Geometry(8, 8, 1024, 1024, transform_bytes=4, schedule="retained-late")
    )
    stripes = witness(Geometry(8, 8, 1024, 1024, transform_bytes=4))
    assert late["feasible"] and stripes["feasible"] and not wide["feasible"]
    a, b = late["counters"], stripes["counters"]
    assert a["weight_contexts"] == b["weight_contexts"] == 512
    assert a["post_digit_coordinate_vectors"] == b["post_digit_coordinate_vectors"]
    assert b["logical_general_source_bytes"] == a["logical_general_source_bytes"] * 8
    assert a["fp32_inverse_accum_vector_additions"] == 72 * 256 * 8
    assert b["fp32_inverse_accum_vector_additions"] == 108 * 256 * 8
    assert (
        a["input_transform_scalar_additions"] == b["input_transform_scalar_additions"]
    )


def test_stripe_late_control_preserves_order_at_fourfold_source_reads():
    late = witness(Geometry(2, 3, 257, 129, transform_bytes=4, schedule="stripe-late"))
    early = witness(Geometry(2, 3, 257, 129, transform_bytes=4))
    assert late["feasible"] and early["feasible"]
    assert (
        late["counters"]["logical_general_source_bytes"]
        == early["counters"]["logical_general_source_bytes"] * 4
    )
    assert late["counters"]["final_valid_scalar_values"] == 4 * 24 * 129
    assert late["counters"]["final_physical_scalar_lanes"] == 4 * 24 * 256


def test_disjoint_address_reservations_and_versioned_dependencies():
    record = witness(Geometry(1, 1, 128, 3))
    for name in ("argument", "result"):
        previous = 0
        for slot in record[name].values():
            assert slot["offset"] % 64 == 0 and slot["offset"] >= previous
            previous = slot["offset"] + slot["bytes"]
    versions = {"general_source": 0, "general_weights": 0}
    for event in record["trace"]:
        for name, value in event["reads"]:
            assert versions[name] == value
        for name, value in event["writes"]:
            assert value == versions.get(name, 0) + 1
            versions[name] = value


def test_reject_unsupported_shape_and_return_capacity_failure_without_witness():
    with pytest.raises(ValueError):
        Geometry(0, 1, 128, 128)
    r = witness(Geometry(8, 8, 1024, 1024, argument_budget=1))
    assert not r["feasible"] and not r["trace"]


@pytest.mark.parametrize("schedule", ["retained-late", "stripe-late", "stripe-scatter"])
@pytest.mark.parametrize("word_bytes", [2, 4])
def test_independent_lifetime_audit_includes_tails_ranges_and_capacity(
    schedule, word_bytes
):
    for n, o in ((1, 3), (257, 129), (1024, 1024)):
        g = Geometry(8, 8, n, o, transform_bytes=word_bytes, schedule=schedule)
        record = witness(g)
        checked = audit(asdict(g), record)
        assert checked["feasible"] == record["feasible"]


@pytest.mark.parametrize(
    "damage", ["overlap", "version", "tag", "count", "drop", "dependency"]
)
def test_reject_invalid_addresses_stale_generations_and_unaccounted_work(damage):
    g = Geometry(1, 1, 257, 129)
    record = deepcopy(witness(g))
    if damage == "overlap":
        record["argument"]["weights"]["offset"] = 0
    elif damage == "version":
        record["trace"][2]["reads"][0][1] += 1
    elif damage == "tag":
        next(e for e in record["trace"] if e["kind"] == "coordinate-product")["tag"][
            1
        ] = 9
    elif damage == "count":
        record["counters"]["logical_general_source_bytes"] += 1
    elif damage == "dependency":
        next(e for e in record["trace"] if e["kind"] == "coordinate-product")[
            "reads"
        ].pop()
    else:
        record["trace"].pop()
    with pytest.raises(AssertionError):
        audit(asdict(g), record)
