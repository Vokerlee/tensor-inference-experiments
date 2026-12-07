"""Conditional scheduling gate for one retained HIGH register.

Ticks and vector operations are declared scenario units, never target-chip
cycles. Result FIFOs have independent access here; their required occupancy
and traffic are reported rather than silently attributed to an SRAM port.
"""

from collections import defaultdict
from dataclasses import dataclass
import heapq

from binary_high_state import DENSE, DELTA, SPARSE, ZERO


@dataclass(frozen=True)
class Configuration:
    array_latency: int = 128
    vector_period: int = 1
    join_period: int = 1
    source_period: int = 1
    shared_argument_port: bool = False
    shared_join_unit: bool = True

    def __post_init__(self):
        if any(
            type(value) is not int or value < 1
            for value in (
                self.array_latency, self.vector_period,
                self.join_period, self.source_period,
            )
        ):
            raise ValueError("positive integer scenario periods required")
        if any(type(value) is not bool for value in (
            self.shared_argument_port, self.shared_join_unit,
        )):
            raise ValueError("boolean sharing scenarios required")


@dataclass(frozen=True)
class Job:
    name: str
    primary: str
    occupancy: int
    latency: int
    release: int
    dependencies: tuple[str, ...]
    priority: tuple[int, ...]
    argument_read: bool = False


def dispatch(jobs):
    """Event-driven deterministic scheduling with optional shared ARG reads.

    Ready joins take priority, then source row order; array jobs win ties.
    Each primary unit has one in-flight issue slot. Latency can exceed issue
    occupancy, so independent array products overlap without serialization.
    """
    nodes = {job.name: job for job in jobs}
    if len(nodes) != len(jobs) or not nodes:
        raise ValueError("unique nonempty job graph required")
    dependents = defaultdict(list)
    remaining = {}
    available = defaultdict(list)
    future = []
    events = []
    free = defaultdict(int)
    timing = {}
    finished = set()
    for job in jobs:
        if (
            job.occupancy < 1 or job.latency < job.occupancy
            or job.release < 0 or len(set(job.dependencies)) != len(job.dependencies)
        ):
            raise ValueError("invalid resource duration or dependencies")
        remaining[job.name] = len(job.dependencies)
        for parent in job.dependencies:
            if parent not in nodes:
                raise ValueError("missing dependency")
            dependents[parent].append(job.name)
        if not job.dependencies:
            heapq.heappush(future, (job.release, job.name))
    clock = 0
    while len(finished) < len(nodes):
        while events and events[0][0] <= clock:
            _, name = heapq.heappop(events)
            finished.add(name)
            for child in dependents[name]:
                remaining[child] -= 1
                if remaining[child] == 0:
                    heapq.heappush(future, (max(clock, nodes[child].release), child))
        while future and future[0][0] <= clock:
            _, name = heapq.heappop(future)
            node = nodes[name]
            heapq.heappush(available[node.primary], (node.priority, name))
        while True:
            candidates = []
            for primary, heap in available.items():
                if not heap or free[primary] > clock:
                    continue
                priority, name = heap[0]
                if nodes[name].argument_read and free["arg"] > clock:
                    continue
                candidates.append((priority, name, primary))
            if not candidates:
                break
            _, name, primary = min(candidates)
            heapq.heappop(available[primary])
            node = nodes[name]
            free[primary] = clock + node.occupancy
            if node.argument_read:
                free["arg"] = clock + 1
            timing[name] = (clock, clock + node.latency)
            heapq.heappush(events, (clock + node.latency, name))
        wake = [value for value in (
            events[0][0] if events else None,
            future[0][0] if future else None,
        ) if value is not None and value > clock]
        for primary, heap in available.items():
            if heap:
                node = nodes[heap[0][1]]
                ready = max(free[primary], free["arg"] if node.argument_read else 0)
                if ready > clock:
                    wake.append(ready)
        if len(finished) == len(nodes):
            break
        if not wake:
            raise ValueError("cyclic or undispatchable graph")
        clock = min(wake)
    return timing


def build(schedule, configuration, *, live):
    jobs = []
    low = []
    dense = []
    sparse = []
    previous_high_join = None
    for row, (route, updates) in enumerate(zip(
        schedule.routes, schedule.updates, strict=True,
    )):
        release = row * configuration.source_period
        low_name = f"low:{row}"
        jobs.append(Job(
            low_name, "array", 1, configuration.array_latency, release, (),
            (1, row, 0), configuration.shared_argument_port,
        ))
        low.append((low_name, f"join:{row}"))
        ready = []
        if route == DENSE:
            name = f"high:{row}"
            jobs.append(Job(
                name, "array", 1, configuration.array_latency, release, (),
                (1, row, 1), configuration.shared_argument_port,
            ))
            ready.append(name)
            consumer = f"join:{row}"
            if live:
                consumer = f"commit:{row}"
                dependencies = (name,) + (
                    (previous_high_join,) if previous_high_join else ()
                )
                jobs.append(Job(
                    consumer, "state_write", 1, 1, release, dependencies,
                    (1, row, 2),
                ))
                ready = [consumer]
            dense.append((name, consumer))
        elif route in (SPARSE, DELTA):
            if route == DELTA and (not live or previous_high_join is None):
                raise ValueError("delta requires a valid live seed")
            dependencies = (
                (previous_high_join,)
                if live and previous_high_join else ()
            )
            for term in range(len(updates)):
                name = f"term:{row}:{term}"
                jobs.append(Job(
                    name, "vector", configuration.vector_period,
                    configuration.vector_period, release, dependencies,
                    (1, row, 3), configuration.shared_argument_port,
                ))
                dependencies = (name,)
            ready.extend(dependencies)
            if not live and updates:
                sparse.append((dependencies[0], f"join:{row}"))
        elif route != ZERO:
            raise ValueError("unknown HIGH route")
        dependencies = [low_name, *ready]
        if row:
            dependencies.append(f"join:{row - 1}")
        jobs.append(Job(
            f"join:{row}",
            "vector" if configuration.shared_join_unit else "join",
            configuration.join_period, configuration.join_period, release,
            tuple(dict.fromkeys(dependencies)), (0, row, 0),
        ))
        if live and route != ZERO:
            previous_high_join = f"join:{row}"
    return jobs, dict(low=low, dense_high=dense, sparse_high=sparse)


def inventory(timing, lifetimes):
    events = []
    held_ticks = 0
    materialized = 0
    for producer, consumer in lifetimes:
        ready, used = timing[producer][1], timing[consumer][0]
        if used < ready:
            raise AssertionError("consumer reads an unavailable value")
        held_ticks += used - ready
        if ready < used:
            events.extend(((ready, 1), (used, -1)))
            materialized += 1
    count = maximum = 0
    for _, delta in sorted(events):
        count += delta
        maximum = max(maximum, count)
    assert count == 0
    return dict(
        peak_vectors=maximum, held_vector_ticks=held_ticks,
        materialized_vectors=materialized,
    )


def simulate(schedule, configuration, *, live):
    jobs, buffers = build(schedule, configuration, live=live)
    timing = dispatch(jobs)
    fifo = {key: inventory(timing, values) for key, values in buffers.items()}
    all_buffers = inventory(timing, [item for values in buffers.values() for item in values])
    rows = len(schedule.routes)
    joins = [timing[f"join:{row}"] for row in range(rows)]
    final_writes = defaultdict(int)
    fifo_reads = defaultdict(int)
    for _, finish in joins:
        final_writes[finish] += 1
    for values in buffers.values():
        for producer, consumer in values:
            ready, used = timing[producer][1], timing[consumer][0]
            if ready < used:
                final_writes[ready] += 1
                fifo_reads[used] += 1
    return dict(
        completion_ticks=max(finish for _, finish in timing.values()),
        first_join_start=joins[0][0], last_join_finish=joins[-1][1],
        array_jobs=sum(job.primary == "array" for job in jobs),
        sparse_update_jobs=sum(job.primary == "vector" and job.name.startswith("term:") for job in jobs),
        join_jobs=rows, live_dense_state_commits=sum(job.primary == "state_write" for job in jobs),
        shared_argument_read_slots=sum(job.argument_read for job in jobs),
        unconsumed=fifo, peak_temporary_vectors=all_buffers["peak_vectors"],
        peak_temporary_payload_bytes=512 * all_buffers["peak_vectors"],
        held_vector_ticks=all_buffers["held_vector_ticks"],
        unelided_fifo_write_vectors=sum(len(values) for values in buffers.values()),
        materialized_fifo_write_vectors=all_buffers["materialized_vectors"],
        materialized_fifo_read_vectors=all_buffers["materialized_vectors"],
        peak_fifo_and_join_writes_per_tick=max(final_writes.values()),
        peak_fifo_reads_per_tick=max(fifo_reads.values(), default=0),
        receiver_state_reservation_bytes=512 if live else 0,
    ), jobs, timing
