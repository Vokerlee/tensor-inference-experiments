"""Cross-check topology and timing inversion against direct schedule enumeration."""

from collections import Counter
from itertools import product

from route_partition_service import timeline
from route_partition_topology import adjacency, assignment_menu, minimum_capacity
from route_partition_windows import controls as window_controls, latest_windows


def audit(edges):
    count = 8
    graph = adjacency(count, edges)
    size = (1, 2, 1, 2, 1, 2, 1, 2)
    _, menu = assignment_menu(graph, edges, size)
    summary = Counter()
    orders = (tuple(range(count)), (0, 4, 1, 5, 2, 6, 3, 7))
    example = None
    for order, gap in product(orders, (2, 4)):
        release = [0] * count
        for position, i in enumerate(order):
            release[i] = gap * position
        for mode, partitions in menu.items():
            ideal, _, _, _ = timeline(order, release, mode, None, (2, 4), 1, size)
            schedules = [(needed, *timeline(order, release, mode, group, (2, 4), 1, size)[:2])
                         for needed, group in partitions]
            for deadline, memory in product((ideal, ideal + gap, ideal + 2 * gap), (2, 4, 8)):
                want = min((needed for needed, end, live in schedules if end <= deadline and live <= memory),
                           default=None)
                windows = latest_windows(order, release, mode, (2, 4), 1, size, memory, deadline)
                got = minimum_capacity(graph, edges, mode, size, windows)
                assert want == got
                summary["tested"] += 1
                if want is None:
                    summary["topology_excluded" if not partitions else "service_excluded"] += 1
                    if partitions and example is None and (len(set(mode)) == 2):
                        example = dict(order=order, release=release, mode=mode, memory=memory, deadline=deadline,
                                       minimum_grouping=min(n for n, _, _ in schedules),
                                       earliest=min(f for _, f, _ in schedules), windows=windows)
                else:
                    summary["feasible"] += 1
                    if want > partitions[0][0]:
                        summary["raised_group_capacity"] += 1
    assert summary["tested"] == summary["feasible"] + summary["topology_excluded"] + summary["service_excluded"]
    return dict(control=window_controls(), summary=dict(summary), witness=example)
