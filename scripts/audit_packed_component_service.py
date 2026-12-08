"""Independent mixed-return trace, ownership, ports and work validation.

No scheduler, packet builder or numerical receiver is imported. This proves a
declared finite witness, not optimal scheduling, physical ports or chip clocks.
"""

from collections import Counter
from math import ceil


def require(condition, message):
    if not condition:
        raise ValueError(message)


def specification(groups, narrow, first_write, layout, sign):
    require(
        layout in ("karatsuba", "packed-components-v1"),
        "declared product layout required",
    )
    require(type(sign) is int and sign in (-1, 1), "signed form required")
    require(bool(groups) and bool(groups[0]), "complete groups required")
    allowed = (1, 3) if layout == "karatsuba" else (1, 2, 3)
    topology = [1 if len(orbit) == 1 else 2 for orbit in groups[0]]
    rows = len(groups[0][0][0])
    require(rows > 0, "nonempty rows required")
    specs = {}
    for g, group in enumerate(groups):
        require(
            [1 if len(o) == 1 else 2 for o in group] == topology,
            "same logical planes across K required",
        )
        if layout == "karatsuba":
            require(
                [len(o) for o in group] == [len(o) for o in groups[0]],
                "undeclared changing physical forms",
            )
        plane = 0
        for orbit, pieces in enumerate(group):
            require(len(pieces) in allowed, "declared physical forms required")
            update = (
                (
                    [
                        "first-acquire",
                        "source-scale",
                        "weight-scale",
                        "zero-test",
                        "zero-select",
                    ]
                    if first_write and g == 0
                    else ["state-read"]
                    + (["widen"] if narrow else [])
                    + ["source-scale", "weight-scale", "state-add"]
                )
                + (["narrow"] if narrow else [])
                + ["state-write"]
            )
            for phase, support in enumerate(pieces):
                require(
                    len(support) == rows and all(type(v) is bool for v in support),
                    "complete Boolean source support required",
                )
                target = plane
                if len(pieces) == 1:
                    stages = update
                elif len(pieces) == 2:
                    stages, target = update, plane + phase
                elif phase == 0:
                    stages, target = ["save-a"], None
                elif phase == 1:
                    stages = ["save-b", "read-a", "real"] + update
                else:
                    target = plane + 1
                    stages = [
                        "read-a-release",
                        "subtract-a" if sign == 1 else "reverse-subtract-a",
                        "read-b-release",
                        "subtract-b" if sign == 1 else "add-b",
                    ] + update
                for row, issued in enumerate(support):
                    specs[g, orbit, phase, row] = (target, issued, tuple(stages))
            plane += topology[orbit]
    return specs, rows, sum(topology)


def resource(stage, contract):
    if stage in ("save-a", "save-b"):
        return "prefix-write"
    if stage in ("read-a", "read-a-release", "read-b-release"):
        return "prefix-read"
    if stage in ("state-read", "state-write"):
        return stage
    if stage == "first-acquire":
        return "control"
    if stage in ("zero-test", "zero-select") and contract["zero_vectors"] is not None:
        return "zero"
    if stage in ("widen", "narrow") and contract["conversion_vectors"] is not None:
        return "conversion"
    return "arithmetic"


def audit(
    groups,
    outputs,
    format,
    contract,
    result,
    *,
    product_layout="karatsuba",
    karatsuba_sign=1,
    initialization="explicit-zero",
):
    require(
        format in ("fp32", "fp16", "bf16")
        and type(outputs) is int
        and 1 <= outputs <= 128,
        "typed bounded output required",
    )
    require(
        initialization in ("explicit-zero", "first-write"),
        "initialization policy required",
    )
    first = initialization == "first-write"
    specs, rows, planes = specification(
        groups, format != "fp32", first, product_layout, karatsuba_sign
    )
    capacities = dict(
        arithmetic=contract["arithmetic_vectors"],
        conversion=contract["conversion_vectors"] or 0,
        control=contract["control_vectors"],
        zero=contract["zero_vectors"] or 0,
    )
    capacities.update(
        {
            name: contract[name.replace("-", "_") + "s"]
            for name in ("state-read", "state-write", "prefix-read", "prefix-write")
        }
    )
    order, cursor = list(specs), 0
    live, prefix, locks, versions, ready = {}, {}, {}, Counter(), set()
    work = Counter()
    high = stalls = 0
    trace = result["trace"]
    require(bool(trace), "complete trace required")
    for slot, frame in enumerate(trace):
        require(frame["slot"] == slot, "contiguous trace slots required")
        used, advanced = Counter(), set()
        for operation in frame["operations"]:
            g, orbit, phase, row, stage = operation
            key, owner = (g, orbit, phase, row), (g, orbit, row)
            require(
                key in live and key not in advanced,
                "one stage per arrived packet per slot required",
            )
            advanced.add(key)
            target, _, stages = specs[key]
            require(
                live[key] < len(stages) and stages[live[key]] == stage,
                "packet stage order differs",
            )
            used[resource(stage, contract)] += 1
            cell = target, row
            a, b = (0, row), (1, row)
            if stage == "save-a":
                require(a not in prefix, "prefix A overwritten")
                prefix[a] = owner
            elif stage == "save-b":
                require(
                    b not in prefix and prefix.get(a) == owner, "prefix B owner differs"
                )
                prefix[b] = owner
            elif stage == "read-a":
                require(prefix.get(a) == owner, "prefix A read owner differs")
            elif stage == "real":
                ready.add(owner)
            elif stage == "read-a-release":
                require(
                    prefix.get(a) == owner and owner in ready,
                    "imaginary prefix A dependency differs",
                )
                del prefix[a]
            elif stage == "read-b-release":
                require(
                    prefix.get(b) == owner and owner in ready,
                    "imaginary prefix B dependency differs",
                )
                del prefix[b]
                ready.remove(owner)
            elif stage in ("state-read", "first-acquire"):
                require(
                    cell not in locks and versions[cell] == g,
                    "coordinate lock or K version differs",
                )
                locks[cell] = owner
            elif stage == "state-write":
                require(
                    locks.get(cell) == owner and versions[cell] == g,
                    "coordinate write ownership differs",
                )
                del locks[cell]
                versions[cell] += 1
            live[key] += 1
            work[stage] += 1
            if live[key] == len(stages):
                del live[key]
        require(
            all(count <= capacities[name] for name, count in used.items()),
            "declared service port capacity exceeded",
        )
        incoming = frame["incoming"]
        if incoming is not None:
            key = tuple(incoming)
            require(
                cursor < len(order)
                and key == order[cursor]
                and len(live) < contract["queue_packets"],
                "ordered finite descriptor offer differs",
            )
            live[key] = 0
            work["fixed-returns"] += int(specs[key][1])
            work["synthetic-zero-packets"] += int(not specs[key][1])
            cursor += 1
        elif cursor < len(order):
            require(
                len(live) == contract["queue_packets"],
                "available descriptor offer omitted",
            )
            stalls += 1
        require(frame["occupancy"] == len(live), "queue occupancy differs")
        high = max(high, len(live))
    require(
        cursor == len(order) and not live and not prefix and not locks and not ready,
        "undrained packets or owners",
    )
    require(
        len(versions) == planes * rows and set(versions.values()) == {len(groups)},
        "all typed cells must receive all K updates",
    )
    require(
        Counter({k: v for k, v in result["work"].items() if v})
        == Counter({k: v for k, v in work.items() if v}),
        "trace and reported work differ",
    )
    width = 4 if format == "fp32" else 2
    arithmetic = sum(
        count
        for stage, count in work.items()
        if stage not in ("fixed-returns", "synthetic-zero-packets", "widen", "narrow")
        and resource(stage, contract) == "arithmetic"
    )
    prefix_needed = product_layout == "karatsuba" or any(
        len(o) == 3 for g in groups for o in g
    )
    expected = dict(
        outputs=outputs,
        rows=rows,
        groups=len(groups),
        planes=planes,
        format=format,
        logical_packet_opportunities=len(specs),
        array_vectors=work["fixed-returns"],
        fixed_fp32_return_bytes=512 * work["fixed-returns"],
        initialization_slots=0
        if first
        else ceil(planes * rows / contract["state_writes"]),
        coordinate_schedule_slots=len(trace),
        descriptor_backpressure_slots=stalls,
        peak_queue_packets=high,
        state_payload_bytes=planes * rows * outputs * width,
        state_initialization_write_bytes=0
        if first
        else planes * rows * outputs * width,
        state_update_read_bytes=work["state-read"] * outputs * width,
        state_update_write_bytes=work["state-write"] * outputs * width,
        prefix_read_bytes=(
            work["read-a"] + work["read-a-release"] + work["read-b-release"]
        )
        * 512,
        prefix_write_bytes=(work["save-a"] + work["save-b"]) * 512,
        prefix_arena_bytes=2 * rows * 512 * int(prefix_needed),
        fifo_raw_bytes=contract["queue_packets"] * 512,
        inflight_state_register_bytes=contract["queue_packets"] * 512,
        descriptor_reservation_bytes=contract["queue_packets"] * 64,
        update_arithmetic_vector_operations=arithmetic,
        update_conversion_vector_operations=work["widen"] + work["narrow"],
        initialization_policy=initialization,
        first_write_control_vector_operations=work["first-acquire"],
        zero_normalization_vector_operations=work["zero-test"] + work["zero-select"],
        first_write_predicate_register_bytes=16 * contract["queue_packets"]
        if first
        else 0,
    )
    if product_layout != "karatsuba" or karatsuba_sign != 1:
        expected.update(product_layout=product_layout, karatsuba_sign=karatsuba_sign)
    if product_layout != "karatsuba":
        expected["packed_mode_descriptor_bytes"] = 64 * ceil(
            16 * sum(len(o) == 2 for g in groups for o in g) / 64
        )
    require(
        all(result.get(key) == value for key, value in expected.items()),
        "reported service inventories or aggregate counts differ",
    )
    return dict(
        packets=len(specs),
        typed_cells=planes * rows,
        stage_operations=sum(
            v
            for k, v in work.items()
            if k not in ("fixed-returns", "synthetic-zero-packets")
        ),
        complete=True,
    )
