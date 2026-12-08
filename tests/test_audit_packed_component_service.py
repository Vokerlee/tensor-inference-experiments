"""Independent trace checks reject hidden work, returns, queues and owners."""

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_packed_component_service import audit
from coherent_update_service import Contract, simulate


def program(rows=3, *, mixed=True):
    flags = (True, False, True)[:rows]
    direct = ((flags,), (flags, flags))
    fallback = ((flags,), (flags, flags, flags))
    return (direct, fallback, direct) if mixed else (direct,) * 3


@pytest.mark.parametrize("format", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("initialization", ["explicit-zero", "first-write"])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_finite_trace_ports_complete_ownership_and_inventories(
    format, sign, initialization, mixed, shared
):
    support = program(mixed=mixed)
    contract = Contract(
        arithmetic_vectors=2, conversion_vectors=None if shared else 1, queue_packets=4
    )
    result = simulate(
        support,
        7,
        format,
        contract,
        trace=True,
        product_layout="packed-components-v1",
        karatsuba_sign=sign,
        initialization=initialization,
    )
    checked = audit(
        support,
        7,
        format,
        asdict(contract),
        result,
        product_layout="packed-components-v1",
        karatsuba_sign=sign,
        initialization=initialization,
    )
    assert checked["complete"] and checked["typed_cells"] == 9
    assert checked["packets"] == (30 if mixed else 27)


@pytest.mark.parametrize(
    "mutation",
    [
        "return",
        "prefix",
        "descriptor",
        "work",
        "occupancy",
        "slot",
        "stage",
        "arrival",
        "drop",
        "sign",
    ],
)
def test_corrupt_finite_trace_or_aggregate_claim_rejects(mutation):
    support = program()
    contract = Contract(queue_packets=4)
    result = deepcopy(
        simulate(
            support,
            7,
            "fp16",
            contract,
            trace=True,
            product_layout="packed-components-v1",
            karatsuba_sign=-1,
        )
    )
    if mutation == "return":
        result["fixed_fp32_return_bytes"] -= 512
    elif mutation == "prefix":
        result["prefix_arena_bytes"] = 0
    elif mutation == "descriptor":
        result["packed_mode_descriptor_bytes"] = 0
    elif mutation == "work":
        result["work"]["source-scale"] -= 1
    elif mutation == "occupancy":
        result["trace"][0]["occupancy"] = 0
    elif mutation == "slot":
        result["trace"][1]["slot"] = 0
    elif mutation == "stage":
        frame = next(f for f in result["trace"] if f["operations"])
        event = list(frame["operations"][0])
        event[-1] = "state-write"
        frame["operations"][0] = event
    elif mutation == "arrival":
        result["trace"][0]["incoming"] = [0, 0, 0, 1]
    elif mutation == "drop":
        result["trace"].pop()
    elif mutation == "sign":
        frame = next(
            f
            for f in result["trace"]
            if any(o[-1] == "reverse-subtract-a" for o in f["operations"])
        )
        frame["operations"] = [
            (*event[:-1], "subtract-a") if event[-1] == "reverse-subtract-a" else event
            for event in frame["operations"]
        ]
    with pytest.raises(ValueError):
        audit(
            support,
            7,
            "fp16",
            asdict(contract),
            result,
            product_layout="packed-components-v1",
            karatsuba_sign=-1,
        )


def test_scheduler_cannot_exceed_declared_ports_even_if_its_counts_match():
    support = program(mixed=False)
    wide = Contract(
        arithmetic_vectors=8,
        conversion_vectors=4,
        state_reads=4,
        state_writes=4,
        queue_packets=32,
    )
    result = simulate(
        support, 7, "fp16", wide, trace=True, product_layout="packed-components-v1"
    )
    narrow = asdict(Contract(queue_packets=32))
    with pytest.raises(ValueError):
        audit(support, 7, "fp16", narrow, result, product_layout="packed-components-v1")
