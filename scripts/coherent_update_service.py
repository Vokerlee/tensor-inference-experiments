"""Finite service for ordinary real, Karatsuba and declared direct-component returns.

Slots are abstract opportunities, not target clocks. A descriptor front end
offers one real or synthesized-zero packet per slot. Every nonzero packet
pays a fixed128-FP32 return. The declared scheduler executes at most one
dependent stage per packet per slot, oldest-ready first, with finite buffers.
Independent1R1W ports permit same-slot forwarding of prefixes, state words
and readiness tags. Arithmetic operations have unit stage latency; this is a
declared scheduling witness, not a reconstruction of an unspecified VPU.
"""

from collections import Counter
from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class Contract:
    arithmetic_vectors: int = 1
    conversion_vectors: int | None = 1
    queue_packets: int = 8
    state_reads: int = 1
    state_writes: int = 1
    prefix_reads: int = 1
    prefix_writes: int = 1
    control_vectors: int = 1
    zero_vectors: int | None = None

    def __post_init__(self):
        fields = (
            self.arithmetic_vectors,
            self.queue_packets,
            self.state_reads,
            self.state_writes,
            self.prefix_reads,
            self.prefix_writes,
            self.control_vectors,
        )
        if (
            any(type(value) is not int or value < 1 for value in fields)
            or (
                self.conversion_vectors is not None
                and (
                    type(self.conversion_vectors) is not int
                    or self.conversion_vectors < 1
                )
            )
            or (
                self.zero_vectors is not None
                and (type(self.zero_vectors) is not int or self.zero_vectors < 1)
            )
        ):
            raise ValueError(
                "positive service capacities and explicit conversion sharing required"
            )


@dataclass
class Packet:
    group: int
    orbit: int
    phase: int
    row: int
    issued: bool
    plane: int | None
    stages: tuple
    cursor: int = 0

    @property
    def owner(self):
        return self.group, self.orbit, self.row


def packets(
    groups, *, narrow, first_write=False, product_layout="karatsuba", karatsuba_sign=1
):
    if (
        type(narrow) is not bool
        or type(first_write) is not bool
        or not groups
        or not groups[0]
        or product_layout not in ("karatsuba", "packed-components-v1")
        or type(karatsuba_sign) is not int
        or karatsuba_sign not in (-1, 1)
    ):
        raise ValueError("nonempty declared groups and explicit format required")
    geometry = tuple(len(orbit) for orbit in groups[0])
    allowed = (1, 3) if product_layout == "karatsuba" else (1, 2, 3)
    if any(len(orbit) not in allowed for group in groups for orbit in group):
        raise ValueError(
            "one real, three Karatsuba or explicitly declared two components required"
        )
    # Physical piece counts may change with K. The logical coordinate planes
    # and their K recurrence must remain identical in every group.
    logical = tuple(1 if pieces == 1 else 2 for pieces in geometry)
    rows = len(groups[0][0][0])
    if rows < 1 or any(
        (
            tuple(len(orbit) for orbit in group) != geometry
            if product_layout == "karatsuba"
            else tuple(1 if len(orbit) == 1 else 2 for orbit in group) != logical
        )
        or any(
            len(piece) != rows or any(type(v) is not bool for v in piece)
            for orbit in group
            for piece in orbit
        )
        for group in groups
    ):
        raise ValueError(
            "complete typed phase support with common region coverage required"
        )
    recurrent_update = (
        ("state-read",)
        + (("widen",) if narrow else ())
        + ("source-scale", "weight-scale", "state-add")
        + (("narrow",) if narrow else ())
        + ("state-write",)
    )
    result = []
    for group_index, group in enumerate(groups):
        update = (
            (
                "first-acquire",
                "source-scale",
                "weight-scale",
                "zero-test",
                "zero-select",
            )
            + (("narrow",) if narrow else ())
            + ("state-write",)
            if first_write and group_index == 0
            else recurrent_update
        )
        plane = 0
        for orbit_index, orbit in enumerate(group):
            for phase, support in enumerate(orbit):
                target = plane
                if len(orbit) == 1:
                    stages = update
                elif len(orbit) == 2:
                    stages, target = update, plane + phase
                elif phase == 0:
                    stages, target = ("save-a",), None
                elif phase == 1:
                    stages = ("save-b", "read-a", "real") + update
                else:
                    stages = (
                        "read-a-release",
                        "subtract-a" if karatsuba_sign == 1 else "reverse-subtract-a",
                        "read-b-release",
                        "subtract-b" if karatsuba_sign == 1 else "add-b",
                    ) + update
                    target = plane + 1
                for row, issued in enumerate(support):
                    result.append(
                        Packet(
                            group_index,
                            orbit_index,
                            phase,
                            row,
                            issued,
                            target,
                            stages,
                        )
                    )
            plane += 1 if len(orbit) == 1 else 2
    return result, rows, plane


def _resource(stage, shared_conversion, separate_zero=False):
    if stage.startswith("save-"):
        return "prefix-write"
    if stage.startswith("read-"):
        return "prefix-read"
    if stage in ("state-read", "state-write"):
        return stage
    if stage == "first-acquire":
        return "control"
    if stage in ("zero-test", "zero-select") and separate_zero:
        return "zero"
    if stage in ("widen", "narrow") and not shared_conversion:
        return "conversion"
    return "arithmetic"


def simulate(
    groups,
    outputs,
    format,
    contract=Contract(),
    *,
    trace=False,
    initialization="explicit-zero",
    product_layout="karatsuba",
    karatsuba_sign=1,
):
    if (
        format not in ("fp32", "fp16", "bf16")
        or type(outputs) is not int
        or not 1 <= outputs <= 128
        or not isinstance(contract, Contract)
        or initialization not in ("explicit-zero", "first-write")
    ):
        raise ValueError(
            "bounded panel, typed state and explicit service contract required"
        )
    first_write = initialization == "first-write"
    jobs, rows, planes = packets(
        groups,
        narrow=format != "fp32",
        first_write=first_write,
        product_layout=product_layout,
        karatsuba_sign=karatsuba_sign,
    )
    prefix, ready, locks, versions = {}, set(), {}, Counter()
    queue, history, work = [], [], Counter()
    cursor = ticks = stalls = high = 0
    shared = contract.conversion_vectors is None
    capacities = {
        "arithmetic": contract.arithmetic_vectors,
        "conversion": contract.conversion_vectors or 0,
        "state-read": contract.state_reads,
        "state-write": contract.state_writes,
        "prefix-read": contract.prefix_reads,
        "prefix-write": contract.prefix_writes,
        "control": contract.control_vectors,
        "zero": contract.zero_vectors or 0,
    }
    initialization_slots = (
        0 if first_write else ceil(planes * rows / contract.state_writes)
    )
    while cursor < len(jobs) or queue:
        available = capacities.copy()
        completed = []
        operations = []
        for job in queue:
            stage, owner = job.stages[job.cursor], job.owner
            resource = _resource(stage, shared, contract.zero_vectors is not None)
            if not available[resource]:
                continue
            cell = job.plane, job.row
            slot_a, slot_b = (0, job.row), (1, job.row)
            if stage == "save-a" and slot_a in prefix:
                continue
            if stage == "save-b" and (slot_b in prefix or prefix.get(slot_a) != owner):
                continue
            if stage == "read-a" and prefix.get(slot_a) != owner:
                continue
            if stage == "read-a-release" and (
                owner not in ready or prefix.get(slot_a) != owner
            ):
                continue
            if stage == "read-b-release" and prefix.get(slot_b) != owner:
                continue
            if stage in ("state-read", "first-acquire") and (
                cell in locks or versions[cell] != job.group
            ):
                continue
            if stage == "save-a":
                prefix[slot_a] = owner
            elif stage == "save-b":
                prefix[slot_b] = owner
            elif stage == "real":
                ready.add(owner)
            elif stage == "read-a-release":
                del prefix[slot_a]
            elif stage == "read-b-release":
                del prefix[slot_b]
                ready.remove(owner)
            elif stage in ("state-read", "first-acquire"):
                locks[cell] = owner
            elif stage == "state-write":
                assert locks.pop(cell) == owner
                versions[cell] += 1
            available[resource] -= 1
            work[stage] += 1
            job.cursor += 1
            operations.append((job.group, job.orbit, job.phase, job.row, stage))
            if job.cursor == len(job.stages):
                completed.append(job)
        if completed:
            done = {id(job) for job in completed}
            queue = [job for job in queue if id(job) not in done]
        incoming = None
        if cursor < len(jobs):
            if len(queue) < contract.queue_packets:
                incoming = jobs[cursor]
                queue.append(incoming)
                work["fixed-returns"] += int(incoming.issued)
                work["synthetic-zero-packets"] += int(not incoming.issued)
                cursor += 1
            else:
                stalls += 1
        high = max(high, len(queue))
        assert len(prefix) <= 2 * rows and len(queue) <= contract.queue_packets
        if trace:
            history.append(
                dict(
                    slot=ticks,
                    operations=operations,
                    incoming=None
                    if incoming is None
                    else (incoming.group, incoming.orbit, incoming.phase, incoming.row),
                    occupancy=len(queue),
                )
            )
        ticks += 1
        if ticks > 100 * len(jobs) + 10:
            raise ValueError("service schedule failed to make bounded progress")
    assert not prefix and not ready and not locks
    assert len(versions) == planes * rows and all(
        value == len(groups) for value in versions.values()
    )
    width = 4 if format == "fp32" else 2
    arithmetic = sum(
        work[stage]
        for stage in (
            "real",
            "subtract-a",
            "subtract-b",
            "source-scale",
            "weight-scale",
            "state-add",
        )
    )
    # Do not insert new zero-count keys into the legacy serialized work schema.
    arithmetic += work.get("reverse-subtract-a", 0) + work.get("add-b", 0)
    zero_operations = work["zero-test"] + work["zero-select"]
    if contract.zero_vectors is None:
        arithmetic += zero_operations
    result = dict(
        outputs=outputs,
        rows=rows,
        groups=len(groups),
        planes=planes,
        format=format,
        logical_packet_opportunities=len(jobs),
        array_vectors=work["fixed-returns"],
        fixed_fp32_return_bytes=512 * work["fixed-returns"],
        initialization_slots=initialization_slots,
        coordinate_schedule_slots=ticks,
        descriptor_backpressure_slots=stalls,
        peak_queue_packets=high,
        state_payload_bytes=planes * rows * outputs * width,
        state_initialization_write_bytes=(
            0 if first_write else planes * rows * outputs * width
        ),
        state_update_read_bytes=work["state-read"] * outputs * width,
        state_update_write_bytes=work["state-write"] * outputs * width,
        prefix_read_bytes=sum(
            work[k] for k in ("read-a", "read-a-release", "read-b-release")
        )
        * 512,
        prefix_write_bytes=(work["save-a"] + work["save-b"]) * 512,
        prefix_arena_bytes=2
        * rows
        * 512
        * int(
            product_layout == "karatsuba"
            or any(len(orbit) == 3 for group in groups for orbit in group)
        ),
        fifo_raw_bytes=contract.queue_packets * 512,
        inflight_state_register_bytes=contract.queue_packets * 512,
        descriptor_reservation_bytes=contract.queue_packets * 64,
        update_arithmetic_vector_operations=arithmetic,
        update_conversion_vector_operations=work["widen"] + work["narrow"],
        initialization_policy=initialization,
        first_write_control_vector_operations=work["first-acquire"],
        zero_normalization_vector_operations=zero_operations,
        # A comparison predicate remains live between zero-test and zero-select.
        # This is fixed128-lane capacity, including N tails, not a host bool/RN.
        first_write_predicate_register_bytes=16 * contract.queue_packets
        if first_write
        else 0,
        work=dict(work),
        trace=history,
    )
    if product_layout != "karatsuba" or karatsuba_sign != 1:
        result.update(product_layout=product_layout, karatsuba_sign=karatsuba_sign)
    if product_layout != "karatsuba":
        selected = sum(len(orbit) == 2 for group in groups for orbit in group)
        result["packed_mode_descriptor_bytes"] = 64 * ceil(16 * selected / 64)
    return result
