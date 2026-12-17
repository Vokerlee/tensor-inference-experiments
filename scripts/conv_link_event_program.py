"""Compile an ordered convolution program whose only shared server is the link."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable

from conv_supported_release_service import INVERSE, RECEIVER, VERTICAL, plan_for, plane_order


@dataclass(frozen=True)
class Event:
    kind: str
    duration: int
    parents: tuple


@dataclass(frozen=True)
class WinogradTail:
    order: tuple[int, ...]
    slots: int
    output_count: int
    emit: Callable


@dataclass(frozen=True)
class PreparedStore:
    slots: int
    write_ticks: int
    wide_read_ticks: int
    narrow_read_ticks: int
    release_raw_on_commit: bool


@dataclass(frozen=True)
class TrialPacking:
    prefix: int
    flag_ticks: int
    pack_first: bool = True
    output_slots: int = 0


class Program:
    def __init__(self):
        self.events = []
        self.last = {}
        self.faces = []
        self.tile_boundaries = [0]
        self.arena = []
        self.arena_leases = []
        self.input_ends = []
        self.input_leases = []
        self.prepared_ends = []
        self.prepared_leases = []
        self.staged = []
        self.packed_leases = []
        self.matrix_starts = []
        self.matrix_returns = []
        self.cast = None

    def add(self, kind, duration, dependencies=(), lagged=(), server=None):
        edges = [(node, 0) for node in dependencies if node is not None]
        edges.extend(lagged)
        if server is not None and server in self.last:
            edges.append((self.last[server], 0))
        index = len(self.events)
        assert all(0 <= source < index for source, _ in edges)
        self.events.append(Event(kind, duration, tuple(dict.fromkeys(edges))))
        if server is not None:
            self.last[server] = index
        return index

    def lease(self, amount, capacity, ready):
        older = [self.arena[index - capacity] for index in range(len(self.arena), len(self.arena) + amount)
                 if index >= capacity]
        assert amount <= capacity
        return self.add("reserve", 0, (ready, *older))

    def release(self, gate, ends):
        self.arena.extend(ends)
        self.arena_leases.extend((gate, event) for event in ends)

    def token(self, owner, ready):
        return self.add(owner, 0, (ready,), server=owner)

    def return_vector(self, ready):
        return self.token("R", self.token("R", ready))


def previous(queue, credit):
    return queue[-credit] if len(queue) >= credit else None


def order_inverse(order):
    # Use plane arrival ranks only, never actual timing or arbitration outcomes.
    needs = {plane: rank for rank, plane in enumerate(order)}
    for node, source in INVERSE.items():
        needs[node] = max(needs[dependency] for dependency in source)
    return sorted(INVERSE, key=lambda node: (needs[node], node))


def inverse(program, ready, order, mode, cost, gate):
    inputs = dict(ready)
    for node in order_inverse(order):
        parents = [inputs[source] for source in INVERSE[node]]
        duration = 2 if node in RECEIVER else cost
        inputs[node] = program.add("vector", duration, parents, server="vector")
    out = [inputs[node] for node in RECEIVER]
    if mode == "local":
        out = [program.return_vector(node) for node in out]
    # U0/U1 replace plane rows 0/1. Their consumers are visited in program order.
    freed = []
    for column in range(4):
        top, bottom = VERTICAL[0, column], VERTICAL[1, column]
        frees = [max(inputs[node] for node, parents in INVERSE.items() if src in parents) for src in (top, bottom)]
        frees.extend((max(inputs[top], inputs[bottom - 1]), inputs[bottom]))
        freed.append(frees)
    plane_slots = [freed[column][row] for row in range(4) for column in range(4)]
    program.release(gate, [*plane_slots, *out])
    return out


def compile_tile(program, row, mode, capacity, rate, spec, observe_ticks=0, winograd_tail=None, *,
                 direct_outputs=4, source_observe_ticks=0, prepared_store=None, trial_packing=None):
    latency, interval, cast_slots, issue, prepare, invert = rate
    wino = mode != "direct"
    assert wino or (winograd_tail is None and prepared_store is None and trial_packing is None)
    if trial_packing is not None:
        assert prepared_store is None and not observe_ticks and not source_observe_ticks
        assert trial_packing.prefix >= 0 and trial_packing.flag_ticks >= 0 and trial_packing.output_slots >= 0
    order = plane_order("site_first") if winograd_tail is None else winograd_tail.order
    plan = plan_for(row, "winograd" if wino else "joint", order)
    _, durations, jobs, targets, _ = plan
    if winograd_tail is not None:
        targets = tuple(range(len(order)))
    cast_counts = Counter(jobs)
    if trial_packing is not None:
        assert all(index < trial_packing.prefix for index in jobs)
        assert trial_packing.prefix <= len(durations)
    writer = program.add("read", 32, (previous(program.input_ends, spec["raw_slots"]),), server="read")
    early = None
    if source_observe_ticks:
        early = program.add("observe_source", source_observe_ticks, (writer,), server="observer_source")
    prepared_credit = None if prepared_store is None else previous(program.prepared_ends, prepared_store.slots)
    transform = program.add("transform", prepare, (writer, prepared_credit), server="transform") if wino else writer
    ready = transform
    if prepared_store is not None:
        ready = program.add("prepared_write", prepared_store.write_ticks, (transform,), server="transform")
    if early is not None:
        ready = program.add("format_ready", 0, (ready, early))
    raw_commit = ready
    if observe_ticks:
        ready = program.add("observe", observe_ticks, (ready,), server="observe")
    slots = 20 if wino else 1
    if winograd_tail is not None:
        slots = winograd_tail.slots
    gate = program.lease(slots, capacity, ready)
    out, planes = [], {}
    for cut, count in enumerate(durations):
        if not wino and cut - 1 in targets:
            gate = program.lease(1, capacity, ready)
        trial = trial_packing is not None and cut < trial_packing.prefix
        tentative = trial and trial_packing.pack_first
        flag_before = None
        if trial and not tentative:
            flag_before = program.add("pack_flag", trial_packing.flag_ticks, (ready,), server="pack_flag")
        output_slots = trial_packing.output_slots if trial else 0
        packed = None
        for _ in range(1 if tentative else cast_counts[cut]):
            earlier = () if program.cast is None else ((program.cast, interval),)
            credit = previous(program.staged, cast_slots)
            encoded = ready if flag_before is None else flag_before
            if prepared_store is not None:
                encoded = program.add("prepared_read_narrow", prepared_store.narrow_read_ticks,
                                      (ready, credit), server="prepared_read")
            launch = program.add("cast_launch", 0, (encoded, credit), earlier)
            program.cast = launch
            if output_slots:
                packed_credit = program.packed_leases[-output_slots][1] if len(program.packed_leases) >= output_slots else None
                dependencies = (packed_credit, previous(program.staged, 1))
            else:
                dependencies = (program.last.get("matrix"), previous(program.staged, 1))
            if tentative:
                # The attempt is scheduled regardless of its eventual width.
                # A packed code cannot be issued, even on a false predicted
                # narrow path, before its exact overflow flag is ready.
                flag = program.add("pack_flag", trial_packing.flag_ticks,
                                   lagged=((launch, latency),), server="pack_flag")
                done = program.add("cast_commit", 0, (*dependencies, flag))
            else:
                done = program.add("cast_commit", 0, dependencies, ((launch, latency),))
            program.staged.append(done)
            if output_slots:
                assert packed is None
                packed = done
        for serial in range(count):
            credit = previous(program.matrix_starts, spec["lhs_slots"])
            operand = None
            if prepared_store is not None and not cast_counts[cut]:
                operand = program.add("prepared_read_wide", prepared_store.wide_read_ticks,
                                      (gate, credit), server="prepared_read")
            staged = program.add("input_ready", 0, (gate, previous(program.staged, 1), credit, operand, flag_before))
            feed = program.token("F", staged)
            if packed is not None and serial == 0:
                # A useful packed value leaves its slot upon transfer.
                # When the flag rejects it, no narrow payload is retained.
                program.packed_leases.append((packed, feed if cast_counts[cut] else packed))
            terminal = serial == count - 1 and cut in targets
            credit = previous(program.matrix_returns, spec["pending_slots"]) if terminal else None
            start = program.add("issue_start", 0, (feed, credit, program.last.get("matrix")))
            program.matrix_starts.append(start)
            result = program.add("matrix", issue, (start,), server="matrix")
        if cut not in targets:
            continue
        if mode == "local":
            returned = program.add("local_plane", spec["local_plane_ticks"], (result,), server="local_plane")
        else:
            returned = program.return_vector(result)
        program.matrix_returns.append(returned)
        if wino:
            planes[order[cut]] = returned
        else:
            placed = program.add("vector", 2, (returned,), server="vector")
            program.release(gate, [placed])
            out.append(placed)
    raw_release = result
    if prepared_store is not None:
        program.prepared_ends.append(result)
        program.prepared_leases.append((transform, result))
        if prepared_store.release_raw_on_commit:
            raw_release = raw_commit
    program.input_ends.append(raw_release)
    program.input_leases.append((writer, raw_release))
    if winograd_tail is not None:
        out = winograd_tail.emit(program, planes, order, mode, invert // 24, gate)
    elif wino:
        out = inverse(program, planes, order, mode, invert // 24, gate)
    expected_outputs = (4 if winograd_tail is None else winograd_tail.output_count) if wino else direct_outputs
    assert len(out) == expected_outputs
    program.faces.append(tuple(out))


def compile_stream(group, mode, count, byte_budget, rate, spec):
    program = Program()
    for tile in range(count):
        compile_tile(program, group[tile % len(group)], mode, byte_budget // 512, rate, spec)
        program.tile_boundaries.append(len(program.events))
    return program


def dependencies(program):
    successors = defaultdict(list)
    for child, event in enumerate(program.events):
        for source, lag in event.parents:
            successors[source].append((child, lag))
    return successors
