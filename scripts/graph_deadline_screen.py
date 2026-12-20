"""Screen bounded representation plans before searching their schedules."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import product


@dataclass(frozen=True)
class Task:
    name: str
    resource: str
    ticks: int
    needs: tuple[str, ...] = ()
    release: int = 0


@dataclass(frozen=True)
class LiveValue:
    producer: str
    readers: tuple[str, ...]
    bytes: int


def screen(tasks, values, capacity, deadline):
    """Return necessary conditions for an exclusive-port deadline."""
    earliest = {}
    latest = {}
    successors = defaultdict(list)
    for task in tasks:
        for pred in task.needs:
            successors[pred].append(task.name)
        earliest[task.name] = max((task.release, *(earliest[p] for p in task.needs))) + task.ticks
    for task in reversed(tasks):
        latest[task.name] = min((deadline, *(latest[s] for s in successors[task.name]))) - task.ticks
    windows = {}
    for task in tasks:
        windows[task.name] = (earliest[task.name] - task.ticks, latest[task.name] + task.ticks)
    chain = max(earliest.values())
    if chain > deadline:
        return dict(reject=["chain"], chain=chain, peak=None, port_overloads={}, windows=windows)

    compulsory_cuts = defaultdict(int)
    for value in values:
        produced_by = windows[value.producer][1]
        consumed_after = max(earliest[read] for read in value.readers)
        if produced_by < consumed_after:
            compulsory_cuts[produced_by] += value.bytes
            compulsory_cuts[consumed_after] -= value.bytes
    peak = live = 0
    for cut in sorted(compulsory_cuts):
        live += compulsory_cuts[cut]
        peak = max(peak, live)

    ports = defaultdict(list)
    for task in tasks:
        lo, hi = windows[task.name]
        ports[task.resource].append((lo, hi, task.ticks))
    overload = {}
    for port, jobs in ports.items():
        excess, lo, hi = max(
            (sum(cost for a, b, cost in jobs if a >= lo and b <= hi) - (hi - lo), lo, hi)
            for lo, hi in product({a for a, _, _ in jobs}, {b for _, b, _ in jobs}) if lo < hi
        )
        if excess > 0:
            overload[port] = dict(excess=excess, start=lo, end=hi)
    reject = (["capacity"] if peak > capacity else []) + (["port"] if overload else [])
    return dict(reject=reject, chain=chain, peak=peak, port_overloads=overload, windows=windows)


def anchor_memory(tasks, values):
    """Measure live bytes required at each reachable task start."""
    ancestors = {}
    for task in tasks:
        ancestors[task.name] = set(task.needs).union(*(ancestors[p] for p in task.needs))
    return {
        task.name: sum(
            value.bytes for value in values
            if value.producer in ancestors[task.name]
            and any(task.name == read or task.name in ancestors[read] for read in value.readers)
        )
        for task in tasks
    }


def exact_schedule(tasks, values, capacity, deadline):
    """Search the finite integer-time control, including deliberate idle ticks."""
    ids = {task.name: i for i, task in enumerate(tasks)}
    predecessor = [sum(1 << ids[name] for name in task.needs) for task in tasks]
    live_intervals = [(1 << ids[v.producer], sum(1 << ids[r] for r in v.readers), v.bytes)
                      for v in values]
    resources = sorted({task.resource for task in tasks})
    final = (1 << len(tasks)) - 1

    @lru_cache(maxsize=None)
    def visit(tick, done, running):
        done |= sum(1 << i for i, end in running if end == tick)
        running = tuple((i, end) for i, end in running if end > tick)
        live = sum(size for producer, readers, size in live_intervals if producer & done and readers & done != readers)
        if live > capacity:
            return None
        if done == final:
            return tick, live, ()
        if tick == deadline:
            return None
        busy = {tasks[i].resource for i, _ in running}
        launched = {i for i, _ in running}
        eligible = defaultdict(list)
        for i, task in enumerate(tasks):
            if (task.resource not in busy and i not in launched and not done & (1 << i)
                    and predecessor[i] & done == predecessor[i] and task.release <= tick
                    and tick + task.ticks <= deadline):
                eligible[task.resource].append(i)
        best = None
        for starts in product(*([None, *eligible[r]] for r in resources)):
            selected = tuple(i for i in starts if i is not None)
            active = tuple(sorted((*running, *((i, tick + tasks[i].ticks) for i in selected))))
            next_step = visit(tick + 1, done, active)
            if next_step is None:
                continue
            finish, later_peak, suffix = next_step
            launches = tuple((tasks[i].name, tick) for i in selected)
            trial = finish, max(live, later_peak), (*launches, *suffix)
            if best is None or trial[:2] < best[:2]:
                best = trial
        return best

    witness = visit(0, 0, ())
    states = visit.cache_info().currsize
    visit.cache_clear()
    return dict(witness=witness, states=states)
