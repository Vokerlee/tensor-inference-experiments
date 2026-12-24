"""Cross-check a two-cut compiler by enumerating actual placements."""
import json
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import combinations_with_replacement, permutations
from pathlib import Path
from random import Random

from two_cut_roles import Trace, allocate, bounds


def direct_costs(trace, capacity):
    """Enumerate both placements, including role changes in either direction.

    Each assignment is tested against every live set. Here records are unit
    sized. A word-size temporary allows swaps even at full occupancy.
    """
    n = len(trace.sizes)
    assert trace.sizes == (1,) * n
    all_masks = range(1 << n)
    early, late = [], []
    for mask in all_masks:
        # Bit i means argument storage, before or after the event.
        count = mask.bit_count()
        min_early = max(load + (mask & ((1 << j) - 1)).bit_count()
                        for j, load in enumerate(trace.inputs))
        max_args = capacity - (n - count)
        if min_early <= max_args:
            early.append((mask, min_early, max_args))

        live = n - count
        max_late = capacity - live
        for j, index in enumerate(trace.release, 1):
            live -= 1 - ((mask >> index) & 1)
            max_late = min(max_late, capacity - live - trace.sums[j])
        if count <= max_late:
            late.append((mask, count, max_late))

    costs = [n + 1] * (capacity + 1)
    for left, low, high in early:
        for right, start, end in late:
            switches = max(0, low - end, start - high)
            costs[switches] = min(costs[switches], (left ^ right).bit_count())
    for i in range(1, len(costs)):
        costs[i] = min(costs[i - 1], costs[i])
    return [cost if cost <= n else None for cost in costs]


def replay(trace, capacity, flexible, plan):
    """Replay the two phases and serialize the handover using vacancies."""
    a, shift = plan.initial_args, plan.switches
    assert 0 <= shift <= min(a, flexible)
    before, after = plan.early_args, plan.late_results
    args = results = 0
    assert trace.inputs[0] <= a
    forward = reverse = 0
    for j, size in enumerate(trace.sizes, 1):
        left = before[j - 1]
        right = after[j - 1]
        assert 0 <= left <= size and 0 <= right <= size
        args += left
        results += size - left
        assert args + trace.inputs[j] <= a
        assert results <= capacity - a
        forward += max(0, size - left - right)
        reverse += max(0, left + right - size)

    # A vacancy can either receive a copy or have its role changed.
    # An R vacancy allows a reverse copy. Count a swap as two moves.
    empty_a, empty_r = a - args, capacity - a - results
    consume, return_holes = forward + shift, reverse
    if not empty_a + empty_r:
        assert consume == return_holes
    else:
        while consume or return_holes:
            first = min(empty_a, consume)
            empty_a -= first
            empty_r += first
            consume -= first
            second = min(empty_r, return_holes)
            empty_r -= second
            empty_a += second
            return_holes -= second
            assert first or second

    a -= shift
    results = sum(after)
    args = sum(trace.sizes) - results
    assert (empty_a, empty_r) == (a - args, capacity - a - results)
    for j, index in enumerate(trace.release, 1):
        results -= after[index]
        args -= trace.sizes[index] - after[index]
        assert args <= a and results + trace.sums[j] <= capacity - a
    assert not args and not results
    return forward, reverse


def verify(trace, capacity, counts):
    limits = bounds(trace)
    # Independent quadratic evaluation of the two instants.
    worst = max(x + z + len(set(range(i)).intersection(trace.release[j:]))
                for i, x in enumerate(trace.inputs)
                for j, z in enumerate(trace.sums))
    assert worst == limits.joint
    direct = direct_costs(trace, capacity)
    for flexible, expected in enumerate(direct):
        plan = allocate(trace, capacity, flexible, limits)
        if plan is None:
            assert expected is None, (trace, capacity, flexible, direct)
            counts["infeasible"] += 1
            continue
        moves = replay(trace, capacity, flexible, plan)
        deficit = max(0, worst - capacity)
        forecast = (max(0, deficit - flexible),
                    max(0, deficit - (capacity - len(trace.sizes))))
        assert moves == forecast and sum(moves) == expected, (
            trace, capacity, flexible, forecast, moves, expected)
        counts["feasible"] += 1
        counts["reverse_needed"] += int(moves[1] > 0)
        counts["opposite_moves"] += int(all(moves))
        counts["moves_and_switches"] += int(bool(sum(moves) and plan.switches))
    counts["traces"] += 1


def exhaustive():
    """All monotone profiles that fit each phase in isolation, all orders."""
    result = []
    for n in range(1, 5):
        for capacity in range(n, n + 3):
            counts = Counter()
            profiles = [(0,) + values for values in
                        combinations_with_replacement(range(capacity + 1), n)
                        if all(v + n - i <= capacity
                               for i, v in enumerate(values, 1))]
            for inputs in profiles:
                for sums in profiles:
                    for release in permutations(range(n)):
                        trace = Trace((1,) * n, release, inputs[::-1], sums)
                        verify(trace, capacity, counts)
            result.append({"units": n, "capacity": capacity, **counts})
            print(result[-1], flush=True)
    return result


def nonmonotone():
    rng = Random(20261224)
    counts = Counter()
    for _ in range(2500):
        n = rng.randint(3, 7)
        capacity = n + rng.randint(0, 3)
        inputs = tuple(rng.randint(0, capacity - i) for i in range(n)) + (0,)
        sums = (0,) + tuple(rng.randint(0, capacity - n + j) for j in range(1, n + 1))
        release = tuple(rng.sample(range(n), n))
        verify(Trace((1,) * n, release, inputs, sums), capacity, counts)
    return dict(counts)


def unequal_widths():
    """Split only the oracle into unit jobs. Preserve the grouped loads."""
    rng = Random(1977)
    checked = 0
    for _ in range(500):
        n = rng.randint(2, 4)
        sizes = tuple(rng.randint(1, 2) for _ in range(n))
        mass = sum(sizes)
        capacity = mass + rng.randint(0, 3)
        release = tuple(rng.sample(range(n), n))
        inputs = tuple(rng.randint(0, capacity - sum(sizes[:i]))
                       for i in range(n)) + (0,)
        sums = (0,) + tuple(rng.randint(0, capacity - sum(sizes[i] for i in release[j:]))
                            for j in range(1, n + 1))
        grouped = Trace(sizes, release, inputs, sums)
        blocks = [tuple(range(sum(sizes[:i]), sum(sizes[:i + 1]))) for i in range(n)]
        unit_release = tuple(u for i in release for u in blocks[i])
        unit_inputs = [inputs[0]]
        unit_sums = [0]
        for j, index in enumerate(release, 1):
            unit_inputs.extend([inputs[j]] * sizes[j - 1])
            unit_sums.extend([sums[j - 1]] * (sizes[index] - 1) + [sums[j]])
        flat = Trace((1,) * mass, unit_release, tuple(unit_inputs), tuple(unit_sums))
        limits = bounds(grouped)
        for flexible, expected in enumerate(direct_costs(flat, capacity)):
            plan = allocate(grouped, capacity, flexible, limits)
            cost = sum(replay(grouped, capacity, flexible, plan)) if plan else None
            assert cost == expected, (grouped, capacity, flexible, cost, expected)
            checked += 1
    return checked


def projection(rows, split, overlap):
    """Emit the actual input releases and partial lifetimes for three panels."""
    plane = [[(i, k) for i in range(rows)] for k in range(3)]
    if overlap:
        birth = plane[0] + [(i, k) for i in range(rows) for k in (1, 2)]
        death = [(i, k) for i in range(rows) for k in (0, 1)] + plane[2]
    else:
        birth = plane[0] + plane[1][:split] + plane[2] + plane[1][split:]
        death = plane[0] + plane[1] + plane[2]

    indices = {value: index for index, value in enumerate(birth)}
    assert len(indices) == 3 * rows
    depth = [0] * rows
    inputs = [192 * rows]
    for i, _ in birth:
        depth[i] += 1
        inputs.append(inputs[-1] - (192 if depth[i] == 3 else 0))
    sums = [0]
    for _, k in death:
        sums.append(sums[-1] + (384, 0, -384)[k])
    return Trace((130,) * (3 * rows), tuple(indices[v] for v in death),
                 tuple(inputs), tuple(sums))


def check_shapes():
    report = "reports/statistics/2026-12-24-panel-release/result.json"
    content = (Path(__file__).resolve().parents[1] / report).read_bytes()
    if sha256(content).hexdigest() != "9ff1eb34fb7c8ef2f9407991290635c2d5897ed6335c33a1102d9760e5a193ec":
        raise ValueError("the panel archive has changed")
    rows, hidden, output = json.loads(content)["shapes"][0]
    assert (hidden, output) == (384, 96)
    residual = 192 * rows
    cases = {}
    for name, split, overlap in (("ordered", rows, False),
                                 ("one_return", 2124, False),
                                 ("overlap", None, True)):
        trace = projection(rows, split, overlap)
        limits = bounds(trace)
        capacity = 41 * 65536 - 32768 - residual
        tests = []
        for payload, flexible in ((capacity, 0), (limits.joint, 0),
                                  (limits.peak, limits.peak)):
            assignment = allocate(trace, payload, flexible, limits)
            moves = replay(trace, payload, flexible, assignment)
            tests.append({"bytes_including_residual": payload + residual,
                          "flexible": flexible, "switches": assignment.switches,
                          "to_argument": moves[0], "to_result": moves[1]})
        cases[name] = {"peak": limits.peak + residual,
                       "joint": limits.joint + residual,
                       "witness": limits.witness, "plans": tests}
    return cases


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"projection": check_shapes(),
              "unequal_width_cases": unequal_widths(),
              "nonmonotone": nonmonotone(),
              "exhaustive": exhaustive()}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
