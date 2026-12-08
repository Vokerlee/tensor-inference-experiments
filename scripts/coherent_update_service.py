"""Finite vector-service witness for ordinary three-return complex products.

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

    def __post_init__(self):
        fields = (
            self.arithmetic_vectors,
            self.queue_packets,
            self.state_reads,
            self.state_writes,
            self.prefix_reads,
            self.prefix_writes,
        )
        if any(type(value) is not int or value < 1 for value in fields) or (
            self.conversion_vectors is not None
            and (
                type(self.conversion_vectors) is not int or self.conversion_vectors < 1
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


def packets(groups, *, narrow):
    if type(narrow) is not bool or not groups or not groups[0]:
        raise ValueError("nonempty declared groups and explicit format required")
    geometry = tuple(len(orbit) for orbit in groups[0])
    if any(pieces not in (1, 3) for pieces in geometry):
        raise ValueError("one real or three Karatsuba pieces required")
    rows = len(groups[0][0][0])
    if rows < 1 or any(
        tuple(len(orbit) for orbit in group) != geometry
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
    update = (
        ("state-read",)
        + (("widen",) if narrow else ())
        + ("source-scale", "weight-scale", "state-add")
        + (("narrow",) if narrow else ())
        + ("state-write",)
    )
    result = []
    for group_index, group in enumerate(groups):
        plane = 0
        for orbit_index, orbit in enumerate(group):
            for phase, support in enumerate(orbit):
                target = plane
                if len(orbit) == 1:
                    stages = update
                elif phase == 0:
                    stages, target = ("save-a",), None
                elif phase == 1:
                    stages = ("save-b", "read-a", "real") + update
                else:
                    stages = (
                        "read-a-release",
                        "subtract-a",
                        "read-b-release",
                        "subtract-b",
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


def _resource(stage, shared_conversion):
    if stage.startswith("save-"):
        return "prefix-write"
    if stage.startswith("read-"):
        return "prefix-read"
    if stage in ("state-read", "state-write"):
        return stage
    if stage in ("widen", "narrow") and not shared_conversion:
        return "conversion"
    return "arithmetic"


def simulate(groups, outputs, format, contract=Contract(), *, trace=False):
    if (
        format not in ("fp32", "fp16", "bf16")
        or type(outputs) is not int
        or not 1 <= outputs <= 128
        or not isinstance(contract, Contract)
    ):
        raise ValueError(
            "bounded panel, typed state and explicit service contract required"
        )
    jobs, rows, planes = packets(groups, narrow=format != "fp32")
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
    }
    # Initialize the payload before offering products; no first-K bypass.
    initialization_slots = ceil(planes * rows / contract.state_writes)
    while cursor < len(jobs) or queue:
        available = capacities.copy()
        completed = []
        operations = []
        for job in queue:
            stage, owner = job.stages[job.cursor], job.owner
            resource = _resource(stage, shared)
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
            if stage == "state-read" and (cell in locks or versions[cell] != job.group):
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
            elif stage == "state-read":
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
    return dict(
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
        state_initialization_write_bytes=planes * rows * outputs * width,
        state_update_read_bytes=work["state-read"] * outputs * width,
        state_update_write_bytes=work["state-write"] * outputs * width,
        prefix_read_bytes=sum(
            work[k] for k in ("read-a", "read-a-release", "read-b-release")
        )
        * 512,
        prefix_write_bytes=(work["save-a"] + work["save-b"]) * 512,
        prefix_arena_bytes=2 * rows * 512,
        fifo_raw_bytes=contract.queue_packets * 512,
        inflight_state_register_bytes=contract.queue_packets * 512,
        descriptor_reservation_bytes=contract.queue_packets * 64,
        update_arithmetic_vector_operations=arithmetic,
        update_conversion_vector_operations=work["widen"] + work["narrow"],
        work=dict(work),
        trace=history,
    )
