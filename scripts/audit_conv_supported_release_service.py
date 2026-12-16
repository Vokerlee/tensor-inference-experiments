"""Audit inverse arithmetic dependencies, in-place aliases and periodic replay."""

import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

from conv_supported_release_service import PROTOCOL, loaded


WIDE, DIRECT = "winograd", "joint"
TRANSFORM = ((1, 1, 1, 0), (0, 1, -1, -1))


def stages():
    jobs = []
    for column in range(4):
        for row, coeff in enumerate(TRANSFORM):
            a, b, c = [(i, column) for i in range(4) if coeff[i]]
            scratch = (row, column)
            prefix = "v", row, column, 0
            finished = "v", row, column, 1
            prereq = [("v", 0, column, 0)] if row else []
            jobs.append((prefix, [a, b], prereq, scratch))
            jobs.append((finished, [prefix, c], [], scratch))
    for y, x in product(range(2), repeat=2):
        a, b, c = [("v", y, j, 1) for j in range(4) if TRANSFORM[x][j]]
        scratch = "out", y, x
        jobs.append((("h", y, x, 0), [a, b], [], scratch))
        jobs.append((("h", y, x, 1), [("h", y, x, 0), c], [], scratch))
    for y, x in product(range(2), repeat=2):
        index = 2 * y + x
        jobs.append((("out", y, x), [("h", y, x, 1)], [("out", (index - 1) // 2, (index - 1) % 2)] if index else [], None))
    return jobs


JOBS = stages()


@lru_cache(maxsize=16384)
def inverse(arrived, before, add, rule):
    available = {site: max(arrived) if rule == "barrier" else time
                 for site, time in zip(product(range(4), repeat=2), arrived, strict=True)}
    unread = Counter(source for _, inputs, _, _ in JOBS for source in inputs)
    leases = {position: position for position in available}
    used = {}
    remaining = list(enumerate(JOBS))
    clock = before
    while remaining:
        eligible = []
        for rank, (name, inputs, ordering, output) in remaining:
            constraints = inputs + ordering
            if rule == "barrier" and output is None:
                constraints += [("h", y, x, 1) for y, x in product(range(2), repeat=2)]
            if all(node in available for node in constraints):
                start = max([clock, *(available[node] for node in constraints)])
                eligible.append((start, output is not None, rank, (name, inputs, ordering, output)))
        begin, _, rank, record = min(eligible, key=lambda version: version[:3])
        remaining.remove((rank, record))
        name, inputs, _, output = record
        end = begin + (2 if output is None else add)
        for source in inputs:
            assert source in leases.values()
            location, = (slot for slot, owner in leases.items() if owner == source)
            unread[source] -= 1
            used[location] = end
        if output is not None:
            assert unread[leases[output]] == 0 if output in leases else True
            leases[output] = name
        available[name] = clock = end
    returns = tuple(available["out", y, x] for y, x in product(range(2), repeat=2))
    ready = max(available["h", y, x, 1] for y, x in product(range(2), repeat=2))
    if rule == "stream_precise":
        frees = [(used[y, x], 512) for y, x in product(range(4), repeat=2)]
    else:
        frees = [(ready, 8192)]
    return returns, tuple(sorted([*frees, *((time, 512) for time in returns)]))


def release_gate(leases, capacity, amount):
    occupancy = sum(size for _, size in leases)
    for when, size in leases:
        if occupancy + amount <= capacity:
            return 0
        occupancy -= size
        if occupancy + amount <= capacity:
            return when
    return 0


def tasks(item, mode, ordering):
    original = item["plans"][mode]
    if mode == DIRECT:
        labels = list(range(36))
    else:
        def dependency_rank(index):
            if ordering == "raster":
                return 0, index
            y, x = divmod(index, 4)
            site = min(2 * i + j for i, j in product(range(2), repeat=2) if TRANSFORM[i][y] and TRANSFORM[j][x])
            return site, index

        labels = sorted(range(16), key=dependency_rank)
    count = Counter(job[0] for job in original["jobs"])
    return [(label, original["duration"][label], count[label], label in original["targets"]) for label in labels]


def replay(state, trace, mode, setting, inputs):
    latency, spacing, staging, issue, prepare, invert = setting["rate"]
    raw, input_transform, conversion, pipeline, matrix, link, receiver, sources, leases = state
    raw = max(raw, sources[-inputs] if len(sources) >= inputs else 0) + 32
    ready = raw
    if mode == WIDE:
        ready = input_transform = max(raw, input_transform) + prepare
    leases = list(leases)
    history = list(pipeline)
    previous_return = True
    outputs = []
    arrivals = [0] * 16
    for index, (tag, count, convert, retire) in enumerate(trace):
        if (mode == DIRECT and previous_return) or index == 0:
            amount = 10240 if mode == WIDE else 512
            gate = release_gate(leases, setting["memory"], amount)
            matrix = max(matrix, gate, ready)
            assert amount + sum(size for finish, size in leases if finish > matrix) <= setting["memory"]
        for _ in range(convert):
            credit = history[-staging] if len(history) >= staging else 0
            conversion = max(ready, conversion + spacing if conversion >= 0 else 0, credit)
            history.append(max(matrix, conversion + latency, history[-1] if history else 0))
        matrix = max(matrix, history[-1] if history else 0) + issue * count
        if retire:
            link = max(link, matrix) + 4
            if mode == WIDE:
                arrivals[tag] = link
            else:
                receiver = max(receiver, link) + 2
                outputs.append(receiver)
                leases.append((receiver, 512))
        previous_return = retire
    if mode == WIDE:
        base = min(receiver, *arrivals)
        relative, last_access = inverse(tuple(time - base for time in arrivals), receiver - base,
                                         invert // 24, setting["rule"])
        outputs = [time + base for time in relative]
        leases.extend((time + base, size) for time, size in last_access)
        receiver = outputs[-1]
    assert len(outputs) == 4
    return ((raw, input_transform, conversion, tuple(history[-staging:]), matrix, link, receiver,
             (*sources, matrix)[-inputs:], tuple(event for event in leases if event[0] > raw)), list(outputs))


def state_key(state, setting):
    raw, transform, launch, history, matrix, returns, sink, inputs, leases = state
    queued = (0,) * (setting["rate"][2] - len(history)) + tuple(max(0, time - raw) for time in history)
    return (max(0, transform - raw), max(0, launch + setting["rate"][1] - raw) if launch >= 0 else 0,
            queued, max(0, matrix - raw), max(0, returns - raw),
            max(0, sink - raw), tuple(max(0, time - raw) for time in inputs),
            tuple((time - raw, size) for time, size in leases if time > raw))


def check_path(group, modes, setting, path, inputs):
    state = (0, 0, -1, (), 0, 0, 0, (), ())
    first, repeat = path["repeat"]
    seen = {}
    traces = [tasks(item, mode, setting["order"]) for item, mode in zip(group, modes, strict=True)]
    for period in range(1, repeat + 1):
        outputs = []
        for trace, mode in zip(traces, modes, strict=True):
            state, sites = replay(state, trace, mode, setting, inputs)
            outputs.append(sites)
        if period == 1:
            assert outputs == path["first"]
        key = state_key(state, setting)
        if period == repeat:
            older, bank, previous = seen[key]
            assert first == older
            assert Fraction(state[0] - bank, repeat - first) == Fraction(*path["drift"])
            assert state[0] - bank == state[6] - previous
        else:
            seen.setdefault(key, (period, state[0], state[6]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    source, rates = loaded(protocol)
    supports = [{(a, b) for a, b in product(range(4), repeat=2) if TRANSFORM[y][a] and TRANSFORM[x][b]}
                for y, x in product(range(2), repeat=2)]
    lower = [min(len(set().union(*subset)) for subset in combinations(supports, count)) for count in range(1, 5)]
    assert lower == [9, 12, 15, 16]
    report = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(raw).hexdigest()
    expected = ((group, order, rule, rate, memory) for group in source
                for order, rule, rate, memory in product(protocol["plane_orders"], protocol["release_models"], rates, protocol["result_bytes"]))
    count = Counter()
    for case, (group, order, release, rate, memory) in zip(report["settings"], expected, strict=True):
        scale = protocol["time_scale"]
        assert case["rate"] == [value if i == 2 else value * scale for i, value in enumerate(rate)]
        assert (case["order"], case["rule"], case["memory"]) == (order, release, memory)
        assert case["key"] == [item["key"] for item in group] and case["family"] == group[0]["family"]
        modes = product((DIRECT, WIDE), repeat=len(group))
        for choice, path in zip(modes, case["cases"], strict=True):
            check_path(group, choice, case, path, protocol["input_slots"])
            count["paths"] += 1
    assert count["paths"] == report["totals"]["evaluated_paths"]
    result = {"counts": {"checked_paths": count["paths"], "settings": len(report["settings"])},
              "totals": report["totals"], "inverse_support_lower": lower}
    (target / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["counts"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
