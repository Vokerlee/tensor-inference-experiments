"""Finite lane reflections inside both raw and Winograd code cells."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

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


def profile(words, grain, position):
    rows = len(words)
    answer = []
    for start in range(0, len(words[0]), grain):
        block = [row[start:start + grain] for row in words]
        grams = tuple(score(block[i], block[j]) for i in range(rows) for j in range(i, rows))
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
    return 7
