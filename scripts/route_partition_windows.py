"""Invert ordered service and source residence into decision windows."""

from itertools import product

from route_partition_service import timeline
from route_partition_topology import fits


def latest_windows(order, release, mode, durations, transition, size, maximum, deadline):
    """Exact group-ready windows under ordered release and ordered dispatch."""
    assert all(release[i] <= release[j] for i, j in zip(order, order[1:]))
    n = len(order)
    completion = [deadline] * n
    for p, i in enumerate(order):
        live = 0
        for j in order[p:]:
            live += size[j]
            if live > maximum:
                completion[p] = min(completion[p], release[j] + durations[mode[i]])
                break

    latest = deadline
    windows = [None] * n
    for p in range(n - 1, -1, -1):
        i = order[p]
        setup = transition if p and mode[order[p - 1]] != mode[i] else 0
        latest = min(latest, completion[p]) - durations[mode[i]] - setup
        windows[i] = release[i], latest
    return tuple(windows)


def controls():
    checked = 0
    order = (0, 2, 1, 3)
    for arrivals, size in product(((0, 2, 4, 6), (0, 0, 2, 2), (0, 4, 5, 6)), ((1, 2, 1, 3), (1, 1, 1, 1))):
        release = [0] * len(order)
        for i, t in zip(order, arrivals, strict=True):
            release[i] = t
        for mode, group in product(product(range(2), repeat=4),
                                   ((0, 1, 2, 3), (0, 1, 0, 1), (0, 1, 1, 0), (0, 0, 0, 0))):
            finish, peak, _, _ = timeline(order, release, mode, group, (2, 4), 1, size)
            for capacity, deadline in product(range(7), (finish - 1, finish, finish + 1)):
                windows = latest_windows(order, release, mode, (2, 4), 1, size, capacity, deadline)
                assert fits(group, windows) == (deadline >= finish and capacity >= peak)
                checked += 1
    return checked
