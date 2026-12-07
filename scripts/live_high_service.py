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
    snapshot_state: bool = False
    reference_only: bool = False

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
            self.snapshot_state, self.reference_only,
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


def build_references(schedule, configuration):
    """Share existing HIGH FIFO results on exact matches, without a HIGH register."""
    jobs = []
    low = []
    references = {}
    previous = None
    for row, (route, updates) in enumerate(zip(schedule.routes, schedule.updates, strict=True)):
        release = row * configuration.source_period
        if previous is not None:
            # Keep the last result until the next source comparison, even if
            # that comparison eventually finds a different mask (no foresight).
            references[previous].append(release)
        low_name = f"low:{row}"
        jobs.append(Job(
            low_name, "array", 1, configuration.array_latency, release, (),
            (1, row, 0), configuration.shared_argument_port,
        ))
        low.append((low_name, f"join:{row}"))
        reference = None
        if route == DENSE:
            reference = f"high:{row}"
            jobs.append(Job(
                reference, "array", 1, configuration.array_latency, release, (),
                (1, row, 1), configuration.shared_argument_port,
            ))
        elif route == SPARSE:
            dependencies = ()
            for term in range(len(updates)):
                reference = f"term:{row}:{term}"
                jobs.append(Job(
                    reference, "vector", configuration.vector_period,
                    configuration.vector_period, release, dependencies,
                    (1, row, 3), configuration.shared_argument_port,
                ))
                dependencies = (reference,)
        elif route == DELTA:
            if updates or previous is None:
                raise ValueError("reference-only execution requires exact repeats")
            reference = previous
        elif route != ZERO:
            raise ValueError("unknown HIGH route")
        dependencies = [low_name]
        if reference is not None:
            references.setdefault(reference, []).append(f"join:{row}")
            dependencies.append(reference)
            previous = reference
        if row:
            dependencies.append(f"join:{row - 1}")
        jobs.append(Job(
            f"join:{row}", "vector" if configuration.shared_join_unit else "join",
            configuration.join_period, configuration.join_period, release,
            tuple(dependencies), (0, row, 0),
        ))
    return jobs, dict(
        low=low,
        dense_high=[(name, tuple(consumers)) for name, consumers in references.items() if name.startswith("high:")],
        sparse_high=[(name, tuple(consumers)) for name, consumers in references.items() if name.startswith("term:")],
        snapshots=[],
    )


def build(schedule, configuration, *, live):
    if live and configuration.reference_only:
        return build_references(schedule, configuration)
    jobs = []
    low = []
    dense = []
    sparse = []
    snapshots = []
    references = {}
    previous_safe = None
    previous_reference = None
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
        state_ready = None
        reference = None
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
                previous = previous_safe if configuration.snapshot_state else previous_high_join
                dependencies = (name,) + (
                    (previous,) if previous else ()
                )
                jobs.append(Job(
                    consumer, "state_write", 1, 1, release, dependencies,
                    (1, row, 2),
                ))
                state_ready = consumer
                ready = [name] if configuration.snapshot_state else [consumer]
            if live and configuration.snapshot_state:
                reference = name
                references[name] = [consumer, f"join:{row}"]
            else:
                dense.append((name, consumer))
        elif route in (SPARSE, DELTA):
            if route == DELTA and (not live or previous_high_join is None):
                raise ValueError("delta requires a valid live seed")
            previous = previous_safe if configuration.snapshot_state else previous_high_join
            dependencies = ((previous,) if live and previous else ())
            for term in range(len(updates)):
                name = f"term:{row}:{term}"
                jobs.append(Job(
                    name, "vector", configuration.vector_period,
                    configuration.vector_period, release, dependencies,
                    (1, row, 3), configuration.shared_argument_port,
                ))
                dependencies = (name,)
            ready.extend(dependencies)
            if live and configuration.snapshot_state:
                state_ready = dependencies[0] if dependencies else None
                if route == DELTA and not updates:
                    reference = previous_reference
                    assert reference is not None
                    references[reference].append(f"join:{row}")
                    ready = [reference]
                else:
                    reference = f"snapshot:{row}"
                    jobs.append(Job(
                        reference, "state_write", 1, 1, release,
                        dependencies, (1, row, 4),
                    ))
                    references[reference] = [f"join:{row}"]
                    state_ready = reference
                    ready = [reference]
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
            if configuration.snapshot_state:
                previous_safe = state_ready
                previous_reference = reference
    for producer, consumers in references.items():
        target = dense if producer.startswith("high:") else snapshots
        target.append((producer, tuple(dict.fromkeys(consumers))))
    return jobs, dict(
        low=low, dense_high=dense, sparse_high=sparse, snapshots=snapshots,
    )


def uses(timing, consumer, *, reads_only=False):
    names = (consumer,) if isinstance(consumer, (str, int)) else consumer
    return sorted({
        timing[name][0] if isinstance(name, str) else name
        for name in names if not reads_only or isinstance(name, str)
    })


def inventory(timing, lifetimes):
    events = []
    held_ticks = 0
    materialized = 0
    for producer, consumer in lifetimes:
        ready, used = timing[producer][1], max(uses(timing, consumer))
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
            ready, used = timing[producer][1], max(uses(timing, consumer))
            if ready < used:
                final_writes[ready] += 1
                for tick in uses(timing, consumer, reads_only=True):
                    fifo_reads[tick] += 1
    return dict(
        completion_ticks=max(finish for _, finish in timing.values()),
        first_join_start=joins[0][0], last_join_finish=joins[-1][1],
        array_jobs=sum(job.primary == "array" for job in jobs),
        sparse_update_jobs=sum(job.primary == "vector" and job.name.startswith("term:") for job in jobs),
        join_jobs=rows,
        live_dense_state_commits=sum(job.name.startswith("commit:") for job in jobs),
        live_snapshot_copies=sum(job.name.startswith("snapshot:") for job in jobs),
        live_snapshot_copy_payload_bytes=512 * sum(job.name.startswith("snapshot:") for job in jobs),
        snapshot_reference_reservation_bytes=2 * rows if live and (configuration.snapshot_state or configuration.reference_only) else 0,
        shared_argument_read_slots=sum(job.argument_read for job in jobs),
        unconsumed=fifo, peak_temporary_vectors=all_buffers["peak_vectors"],
        peak_temporary_payload_bytes=512 * all_buffers["peak_vectors"],
        held_vector_ticks=all_buffers["held_vector_ticks"],
        unelided_fifo_write_vectors=sum(len(values) for values in buffers.values()),
        materialized_fifo_write_vectors=all_buffers["materialized_vectors"],
        materialized_fifo_read_vectors=sum(fifo_reads.values()),
        peak_fifo_and_join_writes_per_tick=max(final_writes.values()),
        peak_fifo_reads_per_tick=max(fifo_reads.values(), default=0),
        receiver_state_reservation_bytes=512 if live and not configuration.reference_only else 0,
    ), jobs, timing
