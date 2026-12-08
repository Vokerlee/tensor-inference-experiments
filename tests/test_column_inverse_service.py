"""Scheduled arithmetic words, bounded ports and paid spatial transactions."""

from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from column_inverse_service import Contract, evaluate, program, simulate
from coordinate_state import CoordinateState
from packed_complex_inverse import inverse


@pytest.mark.parametrize("format", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize(
    "contract",
    [
        Contract(),
        Contract(
            engines=3,
            arithmetic=4,
            conversion=None,
            register_reads=2,
            register_writes=2,
        ),
    ],
)
def test_scheduled_graph_matches_literal_inverse_and_resource_caps(format, contract):
    rng = np.random.default_rng(42)
    state = CoordinateState(36, 3, 7, format)
    for _ in range(3):
        for plane in range(36):
            state.add(
                plane,
                np.ldexp(
                    rng.standard_normal((3, 7), dtype=np.float32),
                    rng.integers(-20, 10, (3, 7)),
                ),
            )
    state.words[0, 0, 0] = np.uint16(0x8000) if format == "bf16" else -0.0
    expected, _ = inverse(state)
    spatial = np.empty((3, 4, 4, 7), np.float32)
    total = Counter()
    for column in (0, 1, 2, 3, 5):
        nodes = program(column, format)
        observed = simulate(nodes, 3, contract, trace=True)
        assert 1 <= observed["peak_active_rows"] <= min(3, contract.engines)
        total.update(observed["resource_vector_operations"])
        slots, orders = defaultdict(Counter), defaultdict(list)
        for item in observed["trace"]:
            orders[item["row"]].extend(item["instructions"])
            for index in item["instructions"]:
                slots[item["slot"]].update(
                    "arithmetic"
                    if resource == "conversion" and contract.conversion is None
                    else resource
                    for resource in nodes[index].resources
                )
        caps = {
            "arithmetic": contract.arithmetic,
            "conversion": contract.conversion,
            "state-read": contract.state_reads,
            "spatial-read": contract.spatial_reads,
            "spatial-write": contract.spatial_writes,
            "rf-read": contract.register_reads,
            "rf-write": contract.register_writes,
        }
        for used in slots.values():
            assert all(value <= caps[key] for key, value in used.items())
        for row in range(3):
            evaluate(nodes, state.words[:, row], spatial[row], order=orders[row])
    np.testing.assert_array_equal(
        spatial.transpose(0, 3, 1, 2).view(np.uint32), expected.view(np.uint32)
    )
    assert total["arithmetic"] == 3 * (
        181 + 36 * (format != "fp32" and contract.conversion is None)
    )
    assert total["conversion"] == 3 * 36 * (
        format != "fp32" and contract.conversion is not None
    )
    assert total["state-read"] == 3 * 36
    assert total["spatial-read"] == 3 * 40
    assert total["spatial-write"] == 3 * 56
    assert total["rf-read"] == 3 * 156
    assert total["rf-write"] == 3 * 108


def test_all_36_real_basis_vectors_match_the_separately_validated_inverse():
    state = CoordinateState(36, 36, 1, "fp32")
    for plane in range(36):
        state.words[plane, plane, 0] = 1
    expected, _ = inverse(state)
    for row in range(36):
        spatial = np.empty((4, 4, 1), np.float32)
        for column in (0, 1, 2, 3, 5):
            evaluate(program(column, "fp32"), state.words[:, row], spatial)
        np.testing.assert_array_equal(spatial.transpose(2, 0, 1), expected[row])


def test_broken_dependency_and_nonfinite_resources_reject():
    nodes = program(3, "fp16")
    with pytest.raises(ValueError):
        simulate((replace(nodes[0], dependencies=frozenset({1})), *nodes[1:]), 1)
    with pytest.raises(ValueError):
        evaluate(
            nodes,
            np.zeros((36, 1), np.float16),
            np.zeros((4, 4, 1), np.float32),
            order=reversed(range(len(nodes))),
        )
    for options in (dict(engines=0), dict(conversion=0), dict(state_reads=True)):
        with pytest.raises(ValueError):
            Contract(**options)
