"""One-pass state minimization for a decision with an internal two-way selector."""

import importlib.util
from itertools import product
import json
from pathlib import Path


def load_control():
    path = Path(__file__).resolve().parents[1] / "2026-12-19-panel-hint-receiver" / "audit.py"
    spec = importlib.util.spec_from_file_location("public_panel", path)
    control = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(control)
    return control


control = load_control()
INPUTS = control.ALPHABET
RULES = ("primary", "tie", "common")
RECEIVERS = ("centered", "relu", "fixed")


def route(x, rule):
    a, b, u, v = x
    i = int(a < b)
    j = i if rule == "common" or (rule == "tie" and u == v) else int(u < v)
    return i, j, x[i], x[2 + j]


def step(state, row, t, k, rule):
    if t >= k:
        i, j, m, d = state
        return i, j, m + row[i], d + row[2 + j]
    updated = tuple(a + b for a, b in zip(state, row))
    return route(updated, rule) if t + 1 == k else updated


def exact(t_max, k, rule):
    """Minimize by full ordered transition rows without using a state bound."""
    layers = [{(0, 0, 0, 0)}]
    for t in range(t_max):
        layers.append({step(s, x, t, k, rule) for s in layers[t] for x in INPUTS})
    widths = {}
    for receiver in RECEIVERS:
        classes = control.partition(
            (state, tuple(control.responses((m + d, m - d), receiver, t_max)))
            for state in layers[-1]
            for m, d in (state[2:],)
        )
        counts = [len(set(classes.values()))]
        for t in reversed(range(t_max)):
            classes = control.partition(
                (s, tuple(classes[step(s, x, t, k, rule)] for x in INPUTS))
                for s in layers[t]
            )
            counts.append(len(set(classes.values())))
        widths[receiver] = counts[::-1]
    return widths


def independent_raw_check(rule, k, widths):
    """All two-block streams, explicit matrix rows and direct integer tests."""
    matrix = (
        ((1, 0, 1, 0), (1, 0, -1, 0)), ((1, 0, 0, 1), (1, 0, 0, -1)),
        ((0, 1, 1, 0), (0, 1, -1, 0)), ((0, 1, 0, 1), (0, 1, 0, -1)),
    )
    table = {r: {} for r in RECEIVERS}
    for path in product(INPUTS, repeat=2):
        a, b, u, v = map(sum, zip(*path[:k]))
        scores = {"primary": (u, v), "tie": (5 * u + a, 5 * v + b), "common": (a, b)}
        left, right = scores[rule]
        selected = 2 * int(b > a) + int(right > left)
        y, z = (sum(sum(c * x for c, x in zip(row, block)) for block in path)
                for row in matrix[selected])
        table["centered"][path] = tuple(abs(y - z + 2 * q) <= 4 for q in range(3))
        table["relu"][path] = tuple(value + q <= 2 for q in range(-2, 7) for value in (y, z))
        table["fixed"][path] = (max(0, y, z) <= 2,)
    for name, answers in table.items():
        for cut in range(3):
            signatures = {tuple(answers[p + s] for s in product(INPUTS, repeat=2 - cut))
                          for p in product(INPUTS, repeat=cut)}
            assert len(signatures) == widths[name][cut]


def tie_counts(t_max, k):
    """Centered receiver with at least one post-choice input, two panels."""
    assert t_max > k > 0
    counts = []
    for t in range(k):
        r = k - t
        # A comparison of the two common sums has increments in [-2, 2].
        undecided = min(4 * t + 1, 4 * r)
        can_lock_zero = t >= r
        can_lock_one = t > r
        interior_pairs = sum(abs(u - v) < r for u, v in product(range(t + 1), repeat=2))
        boundary_pairs_per_side = max(0, t - r + 1)
        both = interior_pairs * (undecided + can_lock_zero + can_lock_one)
        both += boundary_pairs_per_side * (2 * undecided + can_lock_zero + can_lock_one)
        # When one panel is certain only its own contrast sum remains relevant.
        zero = max(0, t - r + can_lock_zero)
        one = max(0, t - r + can_lock_one)
        counts.append(both + zero + one)
    return counts + [2 * (t + 1) for t in range(k, t_max)] + [t_max + 1]


def verify_margin(t_max, k):
    """At what band can a controller ignoring the tie field work?"""
    length = t_max - k
    # In a tie both contrasts equal d at the selection cut. All tail sums
    # and residuals are attainable. Check the full ambiguity at fixed data.
    worst = 0
    for d, q in product(range(k + 1), range(t_max + 1)):
        for u, v in product(range(length + 1), repeat=2):
            lo, hi = sorted((d + u + q, d + v + q))
            if lo <= t_max:
                worst = max(worst, hi - t_max)
    assert worst == length
    return worst


def split(t_max, k):
    """Independently minimize each side of a one-bit interface at step k."""
    def advance(state, row, t):
        a, b, pulse = row
        if t < k:
            u, v = state[0] + a, state[1] + b
            if t + 1 == k:
                j = pulse if u == v else int(u < v)
                return j, v if j else u
            return u, v
        j, value = state
        return j, value + (b if j else a)

    def inputs(t):
        return tuple(product((0, 1), (0, 1), (0, 1) if t + 1 == k else (0,)))

    layers = [{(0, 0)}]
    for t in range(t_max):
        layers.append({advance(s, row, t) for s in layers[t] for row in inputs(t)})
    classes = control.partition((s, tuple(control.responses((s[1], -s[1]), "centered", t_max)))
                                for s in layers[-1])
    payload = [len(set(classes.values()))]
    for t in reversed(range(t_max)):
        classes = control.partition(
            (s, tuple(classes[advance(s, row, t)] for row in inputs(t))) for s in layers[t]
        )
        payload.append(len(set(classes.values())))
    payload.reverse()

    # Minimize the separate signal generator over all ternary common inputs.
    common = tuple(product((-1, 0, 1), repeat=2))
    symbols = {d: int(d < 0) for d in range(-2 * k, 2 * k + 1)}
    router = [1] * (t_max + 1)
    for t in reversed(range(k)):
        symbols = control.partition(
            (d, tuple(symbols[d + a - b] for a, b in common))
            for d in range(-2 * t, 2 * t + 1)
        )
        router[t] = len(set(symbols.values()))

    return {
        "payload": payload,
        "router": router,
        "joint_pairs_if_separate": [a * b for a, b in zip(payload, router)],
    }


def shared_tail(t_max, k):
    """With a shared increment at each remaining step, check all tied outcomes."""
    for d, length in product(range(k + 1), range(t_max - k + 1)):
        expected = tuple(control.responses((d + length, -d - length), "centered", t_max))
        for first in (0, 1):
            # Adding a common-mode offset tests mean subtraction separately.
            values = (first + d + length, first - d - length)
            assert tuple(control.responses(values, "centered", t_max)) == expected


def main():
    report = {}
    for t_max, k in ((2, 1), (2, 2), (6, 6), (7, 6), (8, 6), (8, 1), (8, 3), (8, 5), (8, 7), (8, 8)):
        results = {rule: exact(t_max, k, rule) for rule in RULES}
        if t_max == 2:
            for rule in RULES:
                independent_raw_check(rule, k, results[rule])
        if k < t_max:
            assert results["tie"]["centered"] == tie_counts(t_max, k)
        else:
            assert results["tie"]["centered"] == results["primary"]["centered"]
        results["minimum_band_steps_to_ignore_common"] = verify_margin(t_max, k)
        costs = split(t_max, k)
        shared_tail(t_max, k)
        assert all(a <= b for a, b in zip(results["tie"]["centered"],
                                          costs["joint_pairs_if_separate"]))
        results["separate"] = costs
        if (t_max, k) == (8, 6):
            print("split", costs)
            print("receivers", {r: results[r] for r in RULES})
        report[f"{t_max}/{k}"] = results
        print(t_max, k, {rule: results[rule]["centered"] for rule in RULES})
    print("raw history audit passed")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
