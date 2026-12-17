"""Audit the ordered frontier against complete independent event schedules."""

from collections import Counter
from dataclasses import replace
from itertools import permutations, product
from random import Random

from route_order_catalog import apply_costs, compile_catalog
from route_order_frontier import Service, solve


def event_reference(order, labels, group, service):
    """Simulate source and result occupancy from the actual lifetime events."""
    matrix = 0
    receiver_finished = []
    input_spans = []
    result_spans = []
    cache = [i for i in range(2) if service.rhs_initial & (1 << i)]
    last = None
    effort = 0
    array = rhs = inverse = switches = 0
    for i in order:
        mode = labels[group[i]]
        ready = max(service.release[j] for j, g in enumerate(group) if g == group[i]) + service.observation
        matrix = max(matrix, ready)
        if mode not in cache:
            matrix += service.refill[mode]
            effort += service.refill[mode]
            rhs += service.rhs_sizes[mode]
            if len(cache) == service.rhs_slots:
                cache.pop(0)
        else:
            cache.remove(mode)
        cache.append(mode)
        if service.rhs_capacity is not None:
            while sum(service.rhs_sizes[i] for i in cache) > service.rhs_capacity:
                cache.pop(0)
        if last is not None and last != mode:
            matrix += service.setup
            effort += service.setup
            switches += 1
        demand = service.result_sizes[mode]
        if demand > service.result_credits:
            return None
        while sum(weight for _, end, weight in result_spans if end > matrix) + demand > service.result_credits:
            matrix = min(tick for tick in receiver_finished if tick > matrix)
        start = matrix
        matrix = start + service.matrix[mode]
        ready_result = max(matrix, max(receiver_finished, default=0)) + service.receiver[mode]
        receiver_finished.append(ready_result)
        result_spans.append((start, ready_result, demand))
        input_spans.append((service.release[i], start, service.size[i]))
        effort += service.matrix[mode] + service.receiver[mode]
        array += service.matrix[mode]
        inverse += service.inverse_adds[mode]
        last = mode

    def peak(spans):
        events = Counter()
        for begin, end, weight in spans:
            assert begin <= end
            events[begin] += weight
            events[end] -= weight
        live = maximum = 0
        for tick in sorted(events):
            live += events[tick]
            assert live >= 0
            maximum = max(live, maximum)
        assert live == 0
        return maximum

    assert peak(result_spans) <= service.result_credits
    if service.footprints:
        launches = {i: span[1] for i, span in zip(order, input_spans, strict=True)}
        input_spans = [(tick, max(launches[i] for i in order if users & (1 << i)), weight)
                       for tick, users, weight in service.footprints]
    if peak(input_spans) > service.capacity:
        return None
    resources = (array, rhs, inverse, switches) if service.account_resources else ()
    return receiver_finished[-1], effort, resources


def error_of(labels, unary, edges):
    return sum(row[labels[i]] for i, row in enumerate(unary)) + sum(
        row[2 * labels[i] + labels[j]] for (i, j), row in edges.items())


def independent_pareto(entries):
    return tuple(sorted(row for row in entries if not any(other != row and all(a <= b for a, b in zip(other, row, strict=True)) for other in entries)))


def brute(group, predecessors, service, unary, edges):
    entries = set()
    for order in permutations(range(len(group))):
        indices = {vertex: position for position, vertex in enumerate(order)}
        if any(predecessors[i] & (1 << j) and indices[i] <= indices[j] for i in order for j in order):
            continue
        for labels in product(range(2), repeat=max(group) + 1):
            result = event_reference(order, labels, group, service)
            if result is not None:
                last, effort, resources = result
                entries.add((last, error_of(labels, unary, edges), effort, *resources))
    return independent_pareto(entries)


def check_trace(result, group, predecessors, service, unary, edges):
    for score, trace in result["frontier"]:
        order, modes = map(tuple, zip(*trace, strict=True))
        labels = [None] * (max(group) + 1)
        issued = 0
        for i, bit in trace:
            assert not issued & (1 << i) and predecessors[i] & ~issued == 0
            issued |= 1 << i
            assert labels[group[i]] is None or labels[group[i]] == bit
            labels[group[i]] = bit
        assert sorted(order) == list(range(len(group)))
        timing = event_reference(order, labels, group, service)
        assert tuple(labels[group[i]] for i in order) == modes and timing is not None
        assert (timing[0], error_of(labels, unary, edges), timing[1], *timing[2]) == score


def controls():
    random = Random(20261217)
    cases = 0
    unequal = reprice = shared = 0
    for n, repetitions in ((2, 22), (3, 22), (4, 22), (5, 15), (6, 8)):
        for trial in range(repetitions):
            group = [0]
            for i in range(1, n):
                group.append(random.randrange(max(group) + 2))
            groups = max(group) + 1
            predecessors = tuple(sum(1 << j for j in range(i) if random.randrange(3) == 0) for i in range(n))
            unary = [tuple(random.randrange(-4, 10) for _ in range(2)) for _ in range(groups)]
            edges = {(a, b): tuple(random.randrange(-4, 10) for _ in range(4))
                     for a in range(groups) for b in range(a + 1, groups) if random.randrange(2)}
            service = Service(tuple(random.randrange(7) for _ in range(n)),
                              tuple(random.randrange(1, 4) for _ in range(n)),
                              random.randrange(n + 1), (2, 3), (2, 4), random.randrange(1, 4),
                              random.randrange(3), (1, 2), random.randrange(1, 3), random.randrange(3))
            if trial % 2:
                service = replace(service, result_sizes=(1, 3),
                                  rhs_sizes=(2, 5), rhs_capacity=random.randrange(1, 8))
                unequal += 1
            if trial % 3 == 0:
                service = replace(service, account_resources=True, inverse_adds=(0, 4))
                reprice += 1
            if trial % 4 == 0:
                footprints = []
                for i, tick in enumerate(service.release):
                    for j, later in enumerate(service.release):
                        if j != i and later >= tick and random.randrange(3) == 0:
                            footprints.append((tick, (1 << i) | (1 << j), 1))
                if footprints:
                    service = replace(service, footprints=tuple(footprints))
                    shared += 1
            result = solve(tuple(group), predecessors, service, unary, edges)
            assert tuple(point for point, _ in result["frontier"]) == brute(group, predecessors, service, unary, edges)
            check_trace(result, group, predecessors, service, unary, edges)
            catalog = compile_catalog(tuple(group), predecessors, service)
            priced = apply_costs(catalog, unary, edges)
            assert tuple(coord for coord, _ in priced) == tuple(coord for coord, _ in result["frontier"])
            check_trace(dict(frontier=priced), group, predecessors, service, unary, edges)
            cases += 1
    group = (0, 1, 0)
    service = Service((0, 0, 2), (1, 1, 1), 1, (1, 2), (0, 0), 2, 0, (0, 0), 2)
    unary = ((0, 1), (0, 1))
    fixed = solve(group, (0, 1, 2), service, unary, {})
    flexible = solve(group, (0, 0, 0), service, unary, {})
    assert not fixed["frontier"] and flexible["frontier"][0][0] == (4, 0, 3)
    assert flexible["frontier"][0][1][0] == (1, 0)
    return dict(cases=cases, unequal=unequal, repriced=reprice, shared=shared, arrival_witness=flexible["frontier"][0])
