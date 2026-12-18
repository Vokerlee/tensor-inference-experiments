"""Finite lane reflections inside both raw and Winograd code cells."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

from contrast_operand_lowering import INPUT
from joint_temporal_cells import score, winograd


@dataclass(frozen=True)
class Reflection:
    indices: tuple[int, ...]
    signs: tuple[int, ...]
    step: tuple[int, ...]


def change(a, b, sign):
    return tuple(x - sign * d for x, d in zip(a, b, strict=True))


def admissible(values, step, polarity, intervals, native):
    for x, d, (lo, hi) in zip(values, step, intervals, strict=True):
        candidate = x - polarity * d
        if not lo <= candidate <= hi or (native is not None and candidate not in native):
            return False
    return True


def reflection(first, second, difference, lanes, raw_cells, planes, plane_cells, native):
    """Form the Householder move with two positive and two negative entries."""
    if not any(difference) or any(v % 2 for v in difference):
        return None
    indices = first + second
    if len(set(indices)) != 4:
        return None
    step = tuple(v // 2 for v in difference)
    transformed = winograd(step)
    signs = (1, 1, -1, -1)
    for i, sign in zip(indices, signs, strict=True):
        if not admissible(lanes[i], step, sign, raw_cells[i], native):
            return None
        if not admissible(planes[i], transformed, sign, plane_cells[i], None):
            return None
    return Reflection(indices, signs, step)


def swap_candidates(lanes, signatures, start, stop):
    """Swaps within a code signature also preserve the joint residual Gram."""
    groups = defaultdict(list)
    for i in range(start, stop):
        groups[signatures[i]].append(i)
    for positions in groups.values():
        # Pool each signature once. The common packet extrema stay unchanged
        # because these moves permute the original lane tuples.
        for i, j in combinations(positions, 2):
            if lanes[i] != lanes[j]:
                yield Reflection((i, j), (1, -1), change(lanes[i], lanes[j], 1))


def sums_by_position(lanes, start, stop):
    groups = defaultdict(list)
    for i, j in combinations(range(start, stop), 2):
        values = change(lanes[i], lanes[j], -1)
        parity = tuple(x % 2 for x in values)
        groups[(i + j, parity)].append(((i, j), values))
    return groups


def close_pairs(group, neighborhood):
    """Enumerate all small groups or a multi-axis neighbor set."""
    if neighborhood is None or len(group) <= 8:
        yield from combinations(group, 2)
        return
    used = set()
    for axis in (0, 3):
        order = sorted(group, key=lambda pair: pair[1][axis])
        for index, first in enumerate(order):
            for second in order[index + 1:index + 1 + neighborhood]:
                key = tuple(sorted((first[0], second[0])))
                if key not in used:
                    used.add(key)
                    yield first, second


def positional_candidates(lanes, planes, raw_cells, plane_cells, native, start, stop, neighborhood):
    for group in sums_by_position(lanes, start, stop).values():
        for (first, s0), (second, s1) in close_pairs(group, neighborhood):
            yield reflection(first, second, change(s0, s1, 1), lanes, raw_cells, planes, plane_cells, native)


def interaction(frame):
    affected = tuple(i for i, row in enumerate(INPUT) if row[frame])
    neighbors = tuple(j for j in range(len(INPUT[0])) if j != frame and any(INPUT[i][j] for i in affected))
    return affected, neighbors


def along_frame(step, frame):
    return tuple(step if i == frame else 0 for i in range(len(INPUT[0])))


def stream_swaps(lanes, signatures, start, stop, alternating=False):
    """Swap one stream while holding exactly the neighbors needed by its transform planes."""
    for frame in range(len(INPUT[0])):
        affected, neighbors = interaction(frame)
        groups = defaultdict(list)
        for i in range(start, stop):
            raw, transformed = signatures[i]
            key = (tuple(lanes[i][j] for j in neighbors), raw[frame], tuple(transformed[j] for j in affected),
                   i % 2 if alternating else 0)
            groups[key].append(i)
        for positions in groups.values():
            for i, j in combinations(positions, 2):
                delta = lanes[i][frame] - lanes[j][frame]
                if delta:
                    yield Reflection((i, j), (1, -1), along_frame(delta, frame))


def stream_positional(lanes, planes, raw_cells, plane_cells, native, start, stop, neighborhood, alternating=False):
    """Reflect one stream along a normal orthogonal to its transform neighbors."""
    # The leaves of the temporal interaction graph have one neighbor each.
    for frame in (0, 3):
        _, neighbors = interaction(frame)
        groups = defaultdict(list)
        for i, j in combinations(range(start, stop), 2):
            total = lanes[i][frame] + lanes[j][frame]
            key = (i + j, total % 2, tuple(lanes[i][k] + lanes[j][k] for k in neighbors),
                   i % 2 + j % 2 if alternating else 0)
            groups[key].append(((i, j), (total,) * 4))
        for group in groups.values():
            for (first, s0), (second, s1) in close_pairs(group, neighborhood):
                delta = along_frame(s0[0] - s1[0], frame)
                yield reflection(first, second, delta, lanes, raw_cells, planes, plane_cells, native)


def weight(move, direction):
    return sum(-sign * score(direction[i], move.step) for i, sign in zip(move.indices, move.signs, strict=True))


def disjoint_plan(pool, direction, sense):
    scored = [(sense * weight(move, direction), move) for move in pool]
    scored.sort(key=lambda t: t[0], reverse=True)
    used = set()
    plan = []
    for gain, move in scored:
        if gain <= 0:
            break
        if used.isdisjoint(move.indices):
            plan.append(move)
            used.update(move.indices)
    return plan


def apply(lanes, plan, count):
    output = list(lanes)
    for move in plan[:count]:
        for i, sign in zip(move.indices, move.signs, strict=True):
            output[i] = change(output[i], move.step, sign)
    return tuple(zip(*output, strict=True))


def profile(words, grain, position, full=True):
    rows = len(words)
    answer = []
    for start in range(0, len(words[0]), grain):
        block = [row[start:start + grain] for row in words]
        grams = (tuple(score(block[i], block[j]) for i in range(rows) for j in range(i, rows)) if full else
                 tuple(score(row, row) for row in block))
        sums = tuple(sum(row) for row in block)
        moments = tuple(sum(i * value for i, value in enumerate(row)) for row in block) if position else ()
        answer.append((sums, grams, moments))
    return tuple(answer)


def controls():
    native = set(range(-4, 9))
    intervals = [((-4, 8),) * 4] * 4
    plane_cells = [((-8, 16),) * 4] * 4
    lanes = [(4, 2, 0, 2), (0, 0, 0, 0), (2, 0, 2, 0), (0, 0, 0, 0)]
    planes = list(map(winograd, lanes))
    # 0 + 3 = 1 + 2. The paired sums differ by (2, 2, -2, 2).
    good = reflection((0, 3), (1, 2), (2, 2, -2, 2), lanes, intervals, planes, plane_cells, native)
    assert good is not None
    rows = tuple(zip(*lanes, strict=True))
    after = apply(lanes, [good], 1)
    assert after != rows and profile(after, 4, True) == profile(rows, 4, True)
    recovered = tuple(winograd(lane) for lane in zip(*after, strict=True))
    assert profile(tuple(zip(*planes, strict=True)), 4, True) == profile(tuple(zip(*recovered, strict=True)), 4, True)
    assert reflection((0, 3), (1, 2), (1, 0, 0, 0), lanes, intervals, planes, plane_cells, native) is None
    assert reflection((0, 3), (1, 2), (2, 2, -2, 2), lanes, intervals, planes, plane_cells, {0, 2, 4}) is None
    swaps = list(swap_candidates(lanes, [(1,), (2,), (1,), (3,)], 0, len(lanes)))
    assert len(swaps) == 1 and profile(apply(lanes, swaps, 1), 4, False) == profile(rows, 4, False)
    assert len(list(positional_candidates(lanes, planes, intervals, plane_cells, native, 0, 4, 2))) == 1
    # Reflect frame 0 while holding its operand neighbor, frame 2, constant.
    # Varying frame 1 deliberately allows a covariance unobserved by the energy message.
    local = [(4, 2, 0, 2), (0, 0, 0, 0), (2, 0, 0, 0), (0, 0, 0, 0)]
    local_planes = list(map(winograd, local))
    move, = (m for m in stream_positional(local, local_planes, intervals, plane_cells, native, 0, 4, 2)
             if m is not None)
    rows = tuple(zip(*local, strict=True))
    altered = apply(local, [move], 1)
    assert profile(altered, 4, True, False) == profile(rows, 4, True, False)
    assert profile(altered, 4, True) != profile(rows, 4, True)
    projected = tuple(winograd(lane) for lane in zip(*altered, strict=True))
    assert profile(tuple(zip(*projected, strict=True)), 4, True, False) == profile(
        tuple(zip(*local_planes, strict=True)), 4, True, False)
    striped = [(i, 0, 0, 0) for i in range(1, 5)]
    codes = [((1, 0, 0, 0), (1, 0, 0, 0))] * 4
    same_parity = list(stream_swaps(striped, codes, 0, 4, alternating=True))
    assert [m.indices for m in same_parity] == [(0, 2), (1, 3)]
    return 11
