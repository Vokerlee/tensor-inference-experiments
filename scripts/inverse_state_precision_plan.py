"""Compile a capacity-feasible FP32/BF16 assignment for a streaming inverse."""

from collections import Counter
from itertools import product

from inverse_state_schedule import AXIS, RASTER, expression, identity, ready_program


WIDE = 512
NARROW = 256
HORIZONTAL = ((-1, 1, 0, 0), (0, 0, -1, 1))


def influence(nodes, sinks, leaves=16, readout=None):
    """L1 output sensitivity to each value's additive quantization error."""
    if readout is None:
        readout = tuple(tuple(int(a == b) for a in range(len(sinks))) for b in range(len(sinks)))
    effects = [[0] * len(readout) for _ in range(leaves + len(nodes))]
    for output, row in enumerate(readout):
        for sink, coefficient in zip(sinks, row, strict=True):
            effects[sink][output] = coefficient
    for node in range(len(effects) - 1, leaves - 1, -1):
        for reference in nodes[node - leaves]:
            sign = 1 if reference >= 0 else -1
            parent = identity(reference)
            for output, coefficient in enumerate(effects[node]):
                effects[parent][output] += sign * coefficient
    return tuple(sum(map(abs, effect)) for effect in effects)


def lifetimes(nodes, sinks, steps, leaves=16):
    consumers = Counter(identity(ref) for parents in nodes for ref in parents)
    consumers.update(sinks)
    live = set()
    for step in steps:
        before = set(live)
        if step >= leaves:
            for parent in map(identity, nodes[step - leaves]):
                consumers[parent] -= 1
                if consumers[parent] == 0:
                    live.remove(parent)
        live.add(step)
        yield step, before, set(live)
    assert live == set(sinks)


def required_bytes(nodes, sinks, steps, compressed, leaves=16):
    peak = 0
    for step, before, after in lifetimes(nodes, sinks, steps, leaves):
        if step < leaves:
            peak = max(peak, WIDE + sum(NARROW if v in compressed else WIDE for v in before))
        peak = max(peak, sum(NARROW if v in compressed else WIDE for v in after))
    return peak


def assign(nodes, sinks, steps, budget, leaves=16, readout=None):
    """Minimize a topology-only sensitivity cost over all feasible widths."""
    weights = influence(nodes, sinks, leaves, readout)
    # Live narrow membership is the sufficient state for future feasibility.
    # Preserve the least-cost full history reaching that state.
    states = {frozenset(): (0, 0, ())}
    for step, before, after in lifetimes(nodes, sinks, steps, leaves):
        updated = {}
        for live_narrow, history in states.items():
            incoming = WIDE + WIDE*len(before) - NARROW*len(live_narrow)
            if step < leaves and incoming > budget:
                continue
            remaining = live_narrow.intersection(after)
            for narrow in (False, True) if step not in sinks else (False,):
                assignment = remaining | ({step} if narrow else set())
                if WIDE*len(after) - NARROW*len(assignment) > budget:
                    continue
                score = (history[0] + (weights[step] if narrow else 0),
                         history[1] + int(narrow), history[2] + ((step,) if narrow else ()))
                if assignment not in updated or score < updated[assignment]:
                    updated[assignment] = score
        states = updated
        if not states:
            return None
    return min(states.values())


def controls():
    checked = 0
    nodes = ((0, 1), (2, 3), (4, 5), (4, ~5))
    sinks = (6, 7)
    for order in ((0, 1, 2, 3), (0, 2, 1, 3), (3, 0, 1, 2)):
        program = ready_program(nodes, sinks, order, 4)
        weights = influence(nodes, sinks, 4)
        for capacity in range(512, 2049, 256):
            choices = []
            for flags in product((False, True), repeat=6):
                narrowed = {node for node, flag in enumerate(flags) if flag}
                if required_bytes(nodes, sinks, program["steps"], narrowed, 4) <= capacity:
                    choices.append((sum(weights[node] for node in narrowed), len(narrowed)))
            result = assign(nodes, sinks, program["steps"], capacity, 4)
            assert (None if result is None else result[:2]) == min(choices, default=None)
            checked += 1
    return checked


def plan(readout=None):
    checks = controls()
    options = []
    shared = [4*i+j for i, j in product((1, 2), repeat=2)
              if all(AXIS[y][i] and AXIS[x][j] for y, x in product(range(2), repeat=2))]
    for last in shared:
        order = tuple(leaf for leaf in RASTER if leaf != last) + (last,)
        nodes, sinks = expression("spatial", order)
        program = ready_program(nodes, sinks, order)
        assignment = assign(nodes, sinks, program["steps"], 2048, readout=readout)
        if assignment is not None:
            cost, count, compressed = assignment
            bytes_used = required_bytes(nodes, sinks, program["steps"], set(compressed))
            options.append((cost, count, order, bytes_used, compressed, program))
    sensitivity, count, order, size, compressed, program = min(options)
    return dict(order=order, compressed=compressed, record=size, sensitivity=sensitivity,
                conversions=count, controls=checks, program=program)
