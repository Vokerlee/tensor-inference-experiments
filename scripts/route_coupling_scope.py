"""Check how selecting one route per group changes receiver observability."""

from collections import defaultdict
from itertools import product

from route_coupling_certificate import sign_set
from receiver_route_objective import compile_receiver, enumerate_scores
from receiver_sign_information import robust_cut


SITES = tuple(product(range(2), repeat=3))


def coarsen(assignment, signed_ranges):
    """Combine crossing interactions after imposing equal labels per group."""
    ranges = defaultdict(lambda: [0, 0])
    for (i, j), (lo, hi) in signed_ranges:
        a, b = assignment[i], assignment[j]
        if a != b:
            edge = tuple(sorted((a, b)))
            ranges[edge][0] += lo
            ranges[edge][1] += hi
    return tuple((i, j, sign_set(lo, hi)) for (i, j), (lo, hi) in ranges.items())


def masks():
    return dict(native=tuple(range(8)),
                temporal_pairs=tuple(2 * y + x for _, y, x in SITES),
                temporal_slabs=tuple(t for t, _, _ in SITES),
                distance_slabs=tuple(sum(site) for site in SITES),
                fixed=(0,) * 8)


def quality(reference, first, second, edges, label_costs):
    width = len(reference[0])
    positions = [tuple(range(i * width, (i + 1) * width)) for i in range(len(reference))]
    graph = [(i, j, positions[i], positions[j]) for i, j in edges]
    vector = tuple(v for row in reference for v in row)
    modes = tuple(tuple(a for row in mode for a in row) for mode in (first, second))
    norm, unary, pairs, _ = compile_receiver(vector, modes, positions, graph)
    oracle = list(enumerate_scores(label_costs, unary, pairs, 1))
    return norm, oracle


def supports(rows, use, gain, edges, label_costs, multipliers):
    results = []
    layouts = masks()
    for cohort, (reference, first, second) in enumerate(rows):
        offset = 8 * cohort
        source_edges = [record for record in use if record["edge"][0] // 8 == cohort]
        assert [tuple(i - offset for i in obs["edge"]) for obs in source_edges] == edges
        norm, design_space = quality(reference, first, second, edges, label_costs)
        for name, group in layouts.items():
            size = max(group) + 1
            mixed = {(c, e, labels) for c, e, labels in design_space
                     if all(labels[i] == labels[j] for i in range(8) for j in range(i) if group[i] == group[j])}
            assert len(mixed) == 1 << size
            c_min = []
            for divisor in (32, 64, 128, 256, 512):
                c_min.append(min((c for c, e, _ in mixed if e * divisor**2 <= norm), default=None))
            signs = []
            actual = []
            for mult in multipliers:
                price = max(label_costs) * mult
                threshold = 2 * norm * gain**2
                intervals, known = [], []
                for item, edge in zip(source_edges, edges, strict=True):
                    lo, hi = item["intervals"][0]["dyadic"]
                    intervals.append((edge, (-price * hi - threshold, -price * lo - threshold)))
                    point = -price * item["gold"] - threshold
                    known.append((edge, (point, point)))
                signs.append(robust_cut(size, coarsen(group, intervals)))
                actual.append(robust_cut(size, coarsen(group, known)))
                assert actual[-1] or not signs[-1]
            results.append(dict(cohort=cohort, layout=name, groups=size, modes=len(mixed),
                                budgets=c_min, certified=signs, regular=actual))
    return results
