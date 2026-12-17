"""Measure grouped-decision waiting and source residence in a fixed issue order."""

from collections import Counter


def timeline(order, release, mode, groups, durations, transition, size):
    """Earliest dispatch for a fixed decision partition and serial setup/issue."""
    ready = {}
    if groups is not None:
        for i, g in enumerate(groups):
            ready[g] = max(ready.get(g, 0), release[i])
    finish, busy = 0, 0
    last_mode = None
    events = Counter()
    starts = []
    for i in order:
        group_ready = release[i] if groups is None else ready[groups[i]]
        wait = transition if last_mode is not None and last_mode != mode[i] else 0
        start = max(finish, group_ready) + wait
        starts.append(start)
        finish = start + durations[mode[i]]
        busy += wait + durations[mode[i]]
        events[release[i]] += size[i]
        events[start] -= size[i]
        last_mode = mode[i]
    live, peak = 0, 0
    for tick in sorted(events):
        live += events[tick]
        assert live >= 0
        peak = max(peak, live)
    assert live == 0
    return finish, peak, busy, tuple(starts)


def schedule_menu(programs, durations, order, gap, transition, capacity, retained):
    release = [0] * len(order)
    for position, i in enumerate(order):
        release[i] = position * gap
    size = (1,) * len(order)
    unrestricted = {}
    constrained = {}
    for mode, partitions in programs.items():
        ideal = timeline(order, release, mode, None, durations, transition, size)
        if ideal[1] <= retained:
            unrestricted[mode] = ideal[:3]
        if len(set(mode)) == 1 and mode in unrestricted:
            # A committed uniform fallback does not depend on a late group observation.
            constrained[mode] = ideal[:3]
            continue
        options = [timeline(order, release, mode, layout, durations, transition, size)[:3]
                   for needed, layout in partitions if needed <= capacity]
        feasible = [row for row in options if row[1] <= retained]
        if feasible:
            constrained[mode] = min(feasible)
        assert not feasible or (mode in unrestricted and constrained[mode][0] >= unrestricted[mode][0])
    return unrestricted, constrained


def controls():
    checked = 0
    order = (0, 1, 2)
    for gap in (1, 2, 4):
        release = tuple(i * gap for i in order)
        for group in (None, (0, 1, 2), (0, 0, 1), (0, 1, 0), (0, 0, 0)):
            for mode in ((0, 0, 0), (0, 1, 0), (1, 0, 1)):
                finish, peak, busy, starts = timeline(order, release, mode, group, (2, 3), 1, (1, 2, 3))
                actual = max(sum(size for r, s, size in zip(release, starts, (1, 2, 3), strict=True) if r <= t < s)
                             for t in range(finish + 1))
                assert peak == actual and 0 < busy <= finish
                if group is not None:
                    assert all(starts[i] >= max(release[j] for j in order if group[i] == group[j]) for i in order)
                checked += 1
    base = timeline((0, 1, 2), (0, 4, 8), (0, 1, 0), None, (2, 3), 1, (1, 1, 1))
    held = timeline((0, 1, 2), (0, 4, 8), (0, 1, 0), (0, 1, 0), (2, 3), 1, (1, 1, 1))
    assert base[:2] == (11, 1) and held[:2] == (17, 2)
    return checked
