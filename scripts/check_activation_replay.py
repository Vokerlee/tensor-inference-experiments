"""Finite falsification tests for the activation replay compiler, standard library only."""

import argparse
from collections import Counter
from functools import cache
from itertools import combinations_with_replacement, product
import json
from pathlib import Path

from activation_replay import feedback_plan, latest_acquisitions


def require(condition, *witness):
    if not condition:
        raise AssertionError(witness)


def direct_profiles():
    """Enumerate acquisition times by lifetime, independently of slot matching."""
    horizon = 3
    ticks = tuple(range(1, horizon + 1))
    kinds = []
    for birth in range(horizon):
        for due in range(birth + 1, horizon + 1):
            for mask in range(1 << (due - birth)):
                reads = tuple(birth + 1 + j for j in range(due - birth) if mask >> j & 1)
                kinds.append((birth, due, reads))

    count, schedules, delayed = 0, 0, 0
    for instance in combinations_with_replacement(kinds, 4):
        count += 1
        windows = [(b, d) for b, d, _ in instance]
        slots = [tuple(i for i, (_, _, reads) in enumerate(instance) if t in reads)
                 for t in ticks]
        plan = latest_acquisitions(windows, ticks, slots)
        assigned = [a.slot for a in plan if a.slot is not None]
        require(len(assigned) == len(set(assigned)), instance, plan)
        for i, a in enumerate(plan):
            feasible = (a.tick == windows[i][0] if a.slot is None
                        else i in slots[a.slot] and a.tick == ticks[a.slot])
            require(feasible, instance, plan)

        def occupancy(starts):
            return tuple(sum(start <= t < windows[i][1] for i, start in enumerate(starts))
                         for t in range(horizon))

        observed = occupancy([a.tick for a in plan])
        best = [len(instance)] * horizon
        for starts in product(*[(b, *reads) for b, _, reads in instance]):
            used = [s for i, s in enumerate(starts) if s != windows[i][0]]
            if len(used) != len(set(used)):
                continue
            schedules += 1
            best = list(map(min, best, occupancy(starts)))
        require(tuple(best) == observed, instance, best, plan)
        delayed += any(observed)
    return dict(calendars=count, legal_assignments=schedules, nonzero_storage=delayed)


VIEWS = ((0, 0, 1), (0, 1, 1), (0, 1, 0))


def binary_code_exists(n, slots, views):
    """Test ALL two-class assignments, pruning hereditary failures only.

    Within a class a decoder may choose a new address from every earlier
    answer. It has no access to the code or schedule from the compiler.
    """
    inputs = tuple(product(range(3), repeat=n))
    raw = [[sum(1 << a for a, x in enumerate(inputs) if x[i] == v)
            for v in range(3)] for i in range(n)]
    outputs = []
    for view in views:
        cells = {}
        for a, x in enumerate(inputs):
            answer = tuple(view[v] for v in x)
            cells[answer] = cells.get(answer, 0) | 1 << a
        outputs.append(tuple(cells[tuple(view[v] for v in x)] for x in inputs))

    @cache
    def can_read(group, mode, time):
        if not group or group & ~outputs[mode][(group & -group).bit_length() - 1] == 0:
            return True
        if time == len(slots):
            return False
        for i in slots[time]:
            if all(can_read(group & part, mode, time + 1) for part in raw[i]):
                return True
        return can_read(group, mode, time + 1)

    # Pack the binary corners first to detect impossible prefixes early.
    order = sorted(range(len(inputs)), key=lambda a: inputs[a].count(1))

    def search(depth, groups):
        if depth == len(order):
            return True
        bit = 1 << order[depth]
        for j in range(2 if depth else 1):  # complements are equivalent
            candidate = groups[j] | bit
            if all(can_read(candidate, mode, 0) for mode in range(len(views))):
                child = list(groups)
                child[j] = candidate
                if search(depth + 1, child):
                    return True
        return False

    answer = search(0, [0, 0])
    can_read.cache_clear()
    return answer


def omitted_rows(n, slots, modes):
    plan = feedback_plan(n, slots, modes)
    require(plan.rank == len(slots), slots, plan)
    if plan.obstructed:
        neighbors = sum(bool(set(plan.obstructed).intersection(s)) for s in slots)
        require(modes * neighbors < (modes - 1) * len(plan.obstructed), slots, plan)
        return None
    used = set()
    rows = []
    for reads in plan.reads:
        require(all(p in s for p, s in zip(reads, slots)), reads, slots)
        require(len(set(reads)) == len(slots), reads)
        omitted = tuple(sorted(set(range(n)).difference(reads)))
        require(not used.intersection(omitted), reads, used)
        used.update(omitted)
        rows.append(omitted)
    require(len(rows) == modes, plan)
    return rows


def recover(inputs, views, omitted):
    """The same check works on individual codes and packed lane vectors."""
    for column in zip(*omitted):
        state = 0
        for view, i in zip(views, column):
            state ^= view[inputs[i]]
        for mode, missing in enumerate(column):
            reconstructed = state
            for other, i in enumerate(column):
                if mode != other:
                    reconstructed ^= views[other][inputs[i]]
            require(reconstructed == views[mode][inputs[missing]], inputs, column)


def all_binary_encoders():
    results = {}
    for n in (2, 3):
        nonempty = [tuple(i for i in range(n) if mask >> i & 1) for mask in range(1, 1 << n)]
        for modes in (2, 3):
            views = VIEWS[:modes]
            counts = Counter()
            for slots in product(nonempty, repeat=n - 1):
                # Full rank for n-1 <= 2 nonempty slots iff there are distinct choices.
                if not any(len(set(xs)) == n - 1 for xs in product(*slots)):
                    continue
                actual = binary_code_exists(n, slots, views)
                omitted = omitted_rows(n, slots, modes)
                require(actual == (omitted is not None), n, slots, modes, actual)
                counts["attained" if actual else "excluded"] += 1
                if omitted:
                    for inputs in product(range(3), repeat=n):
                        recover(inputs, views, omitted)
            results[f"{n}_packets_{modes}_views"] = dict(counts)

    # A repeated view invalidates the necessity argument.
    one_source = ((0,),)
    require(omitted_rows(2, one_source, 2) is None)
    require(binary_code_exists(2, one_source, (VIEWS[0], VIEWS[0])))
    return results


def quantized_reader():
    """A shifted U8 input is requantized before an injective W8 projection."""
    modes = 17
    values = range(256)
    views = tuple(tuple((x + offset) // modes for x in values) for offset in range(modes))
    for x in values:
        parts = set()
        for offset, view in enumerate(views):
            parts.add(tuple(y for y in values if view[x] == view[y]))
            high, low = divmod(x, 16)
            digit = high - (low + offset < high) + (low + offset >= high + modes)
            require(view[x] == digit, x, offset)
        require(len(parts) == modes, x)
    require(len(set(zip(*views))) == 256)
    require(all(set(view) == set(range(16)) for view in views))

    adjacent = [(i, i + 1) for i in range(16)]
    omitted = omitted_rows(17, adjacent, 17)
    require(omitted is not None, adjacent)
    require(omitted_rows(17, [(i,) for i in range(16)], 17) is None)
    # A missing edge anywhere splits this path into two components.
    for j in range(16):
        for i in adjacent[j]:
            broken = adjacent.copy()
            broken[j] = (i,)
            require(omitted_rows(17, broken, 17) is None, j, i)

    # Online implementation, one U8 reply per slot. Each possible omitted
    # position is exercised, independently of the compiler's mode permutation.
    for seed in values:
        source = [(seed + 37 * j) % 256 for j in range(17)]
        recover(source, views, omitted)
        parity = 0
        for j, x in enumerate(source):
            parity ^= views[j][x]
        for offset in range(17):
            carry = parity
            rows = [None] * 17
            for j in range(16):
                address = j + (j >= offset)
                require(address in adjacent[j], address, j)
                raw = source[address]
                rows[address] = views[offset][raw]
                carry ^= views[address][raw]
            rows[offset] = carry
            require(rows == [views[offset][x] for x in source], source, offset)
    return dict(raw_levels=256, views=17, levels_per_view=16,
                joint_labels=len(set(zip(*views))), single_edge_failures=32,
                streamed_vectors=256, requests_per_vector=17)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = {
        "schedules": direct_profiles(),
        "binary_encoders": all_binary_encoders(),
        "requantization": quantized_reader(),
    }
    args.output.write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
