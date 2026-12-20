"""Insert a nonpreemptive request into two fixed service orders with movable starts."""

from bisect import bisect_left, bisect_right

from check_transfer_insertion_windows import build_graph


def latest_starts(graph, deadlines, horizon):
    latest = [horizon - length for length in graph["ticks"]]
    for node, deadline in deadlines.items():
        latest[node] = min(latest[node], deadline - graph["ticks"][node])
    for node in reversed(graph["order"]):
        for parent in graph["parents"][node]:
            latest[parent] = min(latest[parent], latest[node] - graph["ticks"][parent])
    return latest


def ancestor_positions(graph, lane):
    positions = {node: i for i, node in enumerate(lane)}
    last = [-1] * len(graph["end"])
    for node in graph["order"]:
        last[node] = max(positions.get(node, -1), max((last[p] for p in graph["parents"][node]), default=-1))
    return last


def joint_window(tasks, lanes, ports, ready, deadline, endpoints, horizon, ticks):
    """Return feasible earliest/latest request starts under fixed lane order.

    Choose one gap per port. End-to-end deadlines induce a latest start
    for each possible successor. Cross-port ancestor ranks remove gaps
    that would create a cycle when the new request becomes a predecessor.
    """
    base = build_graph(tasks, lanes)
    if base is None or base["finish"] > horizon or any(base["end"][i] > d for i, d in endpoints.items()):
        raise ValueError("the original orders must meet the protected deadlines")
    first, second = [lanes[port] for port in ports]
    first_ancestor, second_ancestor = [ancestor_positions(base, lane) for lane in (first, second)]
    latest = latest_starts(base, endpoints, horizon)
    release = base["end"][ready]
    a_ready = [release, *(max(release, base["end"][i]) for i in first)]
    b_ready = [release, *(max(release, base["end"][i]) for i in second)]
    end = deadline - ticks
    a_due = [*(min(end, latest[i] - ticks) for i in first), end]
    b_due = [*(min(end, latest[i] - ticks) for i in second), end]
    b_first_ranks = [first_ancestor[i] for i in second]
    assert b_first_ranks == sorted(b_first_ranks)
    assert b_due == sorted(b_due) and b_ready == sorted(b_ready)
    b_valid = [i for i, (start, stop) in enumerate(zip(b_ready, b_due, strict=True)) if start <= stop]
    b_starts = [b_ready[i] for i in b_valid]
    b_stops = [b_due[i] for i in b_valid]
    earliest = latest_pair = None
    feasible = 0
    for a in range(first_ancestor[ready] + 1, len(first) + 1):
        coarse_lo = second_ancestor[first[a - 1]] + 1 if a else 0
        coarse_hi = bisect_left(b_first_ranks, a)
        lo = max(bisect_left(b_valid, max(coarse_lo, second_ancestor[ready] + 1)),
                 bisect_left(b_stops, a_ready[a]))
        hi = min(bisect_right(b_valid, coarse_hi), bisect_right(b_starts, a_due[a])) - 1
        if a_ready[a] > a_due[a] or lo > hi:
            continue
        feasible += hi - lo + 1
        earlier = max(a_ready[a], b_starts[lo]), a, b_valid[lo]
        later = min(a_due[a], b_stops[hi]), a, b_valid[hi]
        if earliest is None or earlier < earliest:
            earliest = earlier
        if latest_pair is None or later > latest_pair:
            latest_pair = later
    return dict(earliest=earliest, latest=latest_pair, pairs=feasible,
                release=release, deadline=deadline)
