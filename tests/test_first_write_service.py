"""Independent first-K ownership/ports and closed-form cost, including zeros."""

from collections import Counter
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coherent_update_service import Contract, simulate


@pytest.mark.parametrize("format", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("queue", [1, 8])
@pytest.mark.parametrize("zero_vectors", [None, 1])
def test_first_write_trace_keeps_versions_and_pays_controls_and_predicates(
    format, queue, zero_vectors
):
    groups = tuple(
        (((False, True),), ((True, False), (False, True), (True, True)))
        for _ in range(3)
    )
    contract = Contract(
        arithmetic_vectors=2, queue_packets=queue, zero_vectors=zero_vectors
    )
    reference = simulate(groups, 7, format, contract)
    result = simulate(
        groups, 7, format, contract, trace=True, initialization="first-write"
    )
    assert result["array_vectors"] == reference["array_vectors"]
    assert (
        result["work"]["synthetic-zero-packets"]
        == reference["work"]["synthetic-zero-packets"]
    )
    assert (
        result["state_initialization_write_bytes"]
        == result["initialization_slots"]
        == 0
    )
    assert result["work"]["first-acquire"] == 6
    assert result["work"]["state-read"] == 12
    assert result["work"]["state-write"] == 18
    assert result["work"]["state-add"] == 12
    assert result["zero_normalization_vector_operations"] == 12
    assert result["first_write_predicate_register_bytes"] == 16 * queue
    assert result["update_arithmetic_vector_operations"] == reference[
        "update_arithmetic_vector_operations"
    ] - 6 + (12 if zero_vectors is None else 0)
    assert result["update_conversion_vector_operations"] == reference[
        "update_conversion_vector_operations"
    ] - (6 if format != "fp32" else 0)
    locks, versions, last = {}, Counter(), {}
    for frame in result["trace"]:
        resources = Counter()
        for group, orbit, phase, row, stage in frame["operations"]:
            cell, owner = (0 if orbit == 0 else phase, row), (group, orbit, row)
            key = (group, orbit, phase, row)
            assert last.get(key, -1) < frame["slot"]
            last[key] = frame["slot"]
            if stage in ("state-read", "first-acquire"):
                assert cell not in locks and versions[cell] == group
                assert stage == ("first-acquire" if group == 0 else "state-read")
                locks[cell] = owner
                resources["control" if group == 0 else "state-read"] += 1
            elif stage == "state-write":
                assert locks.pop(cell) == owner
                versions[cell] += 1
                resources[stage] += 1
            elif stage in ("zero-test", "zero-select"):
                assert group == 0 and locks[cell] == owner
                resources["arithmetic" if zero_vectors is None else "zero"] += 1
            elif stage.startswith("save-"):
                resources["prefix-write"] += 1
            elif stage.startswith("read-"):
                resources["prefix-read"] += 1
            elif stage in ("widen", "narrow"):
                resources["conversion"] += 1
            else:
                resources["arithmetic"] += 1
        assert resources["arithmetic"] <= 2
        for name in (
            "control",
            "state-read",
            "state-write",
            "prefix-read",
            "prefix-write",
            "conversion",
            "zero",
        ):
            assert resources[name] <= (zero_vectors or 0 if name == "zero" else 1)
    assert not locks and len(versions) == 6 and set(versions.values()) == {3}


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(control_vectors=0),
        dict(control_vectors=True),
        dict(zero_vectors=0),
        dict(zero_vectors=True),
    ],
)
def test_first_write_resource_capacities_are_explicit(kwargs):
    with pytest.raises(ValueError):
        Contract(**kwargs)
