"""Plan result-cell lifetimes for a fixed rounded inverse DAG."""

import argparse
from collections import Counter
import gzip
from itertools import permutations, product
import json
from pathlib import Path
from struct import Struct


AXIS = ((1, 1, 1, 0), (0, 1, -1, -1))
RASTER = tuple(range(16))
COLUMNS = tuple(4 * i + j for j, i in product(range(4), repeat=2))
FLOAT = Struct("<f")


def f32(value):
    return FLOAT.unpack(FLOAT.pack(value))[0]


def expression(kind, order=RASTER):
    """Build signed additions; negative leaf references are encoded as ~id."""
    nodes = []

    def reduce(terms):
        value, *tail = terms
        for term in tail:
            nodes.append((value, term))
            value = 15 + len(nodes)
        return value

    if kind == "spatial":
        sinks = tuple(reduce([plane if AXIS[y][plane // 4] * AXIS[x][plane % 4] > 0 else ~plane
                              for plane in order if AXIS[y][plane // 4] * AXIS[x][plane % 4]])
                      for y, x in product(range(2), repeat=2))
    else:
        assert kind in ("vertical", "horizontal")
        first = {}
        for out, inner in product(range(2), range(4)):
            terms = []
            for axis, sign in enumerate(AXIS[out]):
                if sign:
                    plane = 4 * axis + inner if kind == "vertical" else 4 * inner + axis
                    terms.append(plane if sign > 0 else ~plane)
            first[out, inner] = reduce(terms)
        sinks = []
        for y, x in product(range(2), repeat=2):
            out, other = (y, x) if kind == "vertical" else (x, y)
            sinks.append(reduce([first[out, inner] if sign > 0 else ~first[out, inner]
                                 for inner, sign in enumerate(AXIS[other]) if sign]))
        sinks = tuple(sinks)
    return tuple(nodes), sinks


def identity(index):
    return index if index >= 0 else ~index


def bit_ids(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def ready_program(nodes, sinks, order, leaves=16, emit_early=False):
    """Eager schedule, retaining spatial outputs through the final transfer by default."""
    consumers = Counter(identity(term) for parent in nodes for term in parent)
    consumers.update(sinks)
    done, memory = set(), set()
    largest = 0
    steps = []
    milestones = []
    peak_before = []
    for leaf in order:
        assert leaf not in memory and 0 <= leaf < leaves
        done.add(leaf)
        memory.add(leaf)
        steps.append(leaf)
        largest = max(largest, len(memory))
        peak_before.append(len(memory))
        work = []
        produced = []
        for key, parents in enumerate(nodes, leaves):
            if key in done or any(identity(parent) not in done for parent in parents):
                continue
            assert all(identity(parent) in memory for parent in parents)
            for reference in parents:
                parent = identity(reference)
                consumers[parent] -= 1
                if consumers[parent] == 0:
                    memory.remove(parent)
            memory.add(key)
            done.add(key)
            work.append(key)
            steps.append(key)
            largest = max(largest, len(memory))
            if key in sinks:
                produced.append(key)
                if emit_early:
                    memory.remove(key)
        milestones.append(dict(leaf=leaf, operations=work, outputs=produced, live=len(memory)))
    assert len(done) == leaves + len(nodes) and (memory == (set() if emit_early else set(sinks)))
    return dict(order=tuple(order), peak=largest, after_arrival=peak_before, milestones=milestones, steps=steps)


class Frontiers:
    """Subset transitions with eager evaluation and last-use destination aliasing."""

    def __init__(self, nodes, sinks, leaves=16, emit_early=False):
        self.leaves = leaves
        self.emit_early = emit_early
        needs = [1 << i for i in range(leaves)]
        readers = [0] * (leaves + len(nodes))
        self.parents = []
        self.sinks = sum(1 << sink for sink in sinks)
        for key, refs in enumerate(nodes, leaves):
            a, b = map(identity, refs)
            self.parents.append((a, b))
            needs.append(needs[a] | needs[b])
            readers[a] |= 1 << key
            readers[b] |= 1 << key
        self.readers = tuple(readers)
        self.complete = (1 << leaves) - 1
        closures, live = [], []
        for prefix in range(self.complete + 1):
            closure = prefix
            for key, required in enumerate(needs[leaves:], leaves):
                if required & ~prefix == 0:
                    closure |= 1 << key
            held = 0
            for key in bit_ids(closure):
                if readers[key] & ~closure or (self.sinks & (1 << key) and not emit_early):
                    held |= 1 << key
            closures.append(closure)
            live.append(held)
        self.closures = closures
        self.live = live

    def transition(self, prefix, key):
        bit = 1 << key
        done = self.closures[prefix] | bit
        live = self.live[prefix] | bit
        target = self.closures[prefix | bit]
        peak = live.bit_count()
        for task in bit_ids(target ^ done):
            task_bit = 1 << task
            done |= task_bit
            for parent in self.parents[task - self.leaves]:
                assert live & (1 << parent)
                if self.readers[parent] & ~done == 0 and not self.sinks & (1 << parent):
                    live &= ~(1 << parent)
            live |= task_bit
            peak = max(peak, live.bit_count())
            if self.emit_early and self.sinks & task_bit:
                live ^= task_bit
        assert live == self.live[prefix | bit]
        return peak

    def solve(self):
        cost = [0] * (self.complete + 1)
        choice = [-1] * (self.complete + 1)
        for prefix in range(self.complete - 1, -1, -1):
            cost[prefix], choice[prefix] = min(
                (max(self.transition(prefix, key), cost[prefix | (1 << key)]), key)
                for key in bit_ids(self.complete ^ prefix)
            )
        order = []
        prefix = 0
        while prefix != self.complete:
            key = choice[prefix]
            order.append(key)
            prefix |= 1 << key
        return cost[0], tuple(order)


def evaluate(planes, nodes, sinks):
    # All values are initially binary32. A binary64 sum or difference of
    # two binary32 operands followed by binary32 rounding suffices here.
    values = list(planes)
    for left, right in nodes:
        a = values[left] if left >= 0 else -values[~left]
        b = values[right] if right >= 0 else -values[~right]
        values.append(f32(a + b))
    return tuple(values[index] for index in sinks)


def controls():
    checked = 0
    for parents in permutations(range(4)):
        nodes = ((parents[0], parents[1]), (parents[2], parents[3]), (4, 5), (4, ~5))
        sinks = (6, 7)
        for early in (False, True):
            bank = Frontiers(nodes, sinks, 4, early)
            best, order = bank.solve()
            expected = []
            for candidate in permutations(range(4)):
                prefix = peak = 0
                for leaf in candidate:
                    peak = max(peak, bank.transition(prefix, leaf))
                    prefix |= 1 << leaf
                literal = ready_program(nodes, sinks, candidate, 4, early)
                assert literal["peak"] == peak
                expected.append(peak)
                checked += 1
            assert best == min(expected) == ready_program(nodes, sinks, order, 4, early)["peak"]
    planes = [0.0] * 16
    planes[0], planes[1], planes[4] = float(2**24), 1.0, -float(2**24)
    assert evaluate(planes, *expression("vertical"))[0] == 1.0
    assert evaluate(planes, *expression("horizontal"))[0] == 0.0
    return checked


def study():
    checked = controls()
    cases = {}
    for kind in ("vertical", "horizontal", "spatial"):
        nodes, sinks = expression(kind)
        cases[kind] = {}
        for early in (False, True):
            result = {"raster": ready_program(nodes, sinks, RASTER, emit_early=early),
                      "columns": ready_program(nodes, sinks, COLUMNS, emit_early=early)}
            lower, best = Frontiers(nodes, sinks, emit_early=early).solve()
            result["optimal"] = ready_program(nodes, sinks, best, emit_early=early)
            result["additions"] = len(nodes)
            result["visited_subsets"] = 2**16
            assert result["optimal"]["peak"] == lower
            cases[kind]["early" if early else "hold"] = result
    return dict(controls=checked, programs=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = study()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "schedule.json.gz").write_bytes(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))
    print(f"Verified {report['controls']} small orders and six exact 16-leaf schedules", flush=True)


if __name__ == "__main__":
    main()
