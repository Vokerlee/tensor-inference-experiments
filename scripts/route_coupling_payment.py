"""Price source summaries and pilot projections without assuming overlap."""

from itertools import product

from route_coupling_certificate import ceil_sqrt, dot


def tail_control(left, right, pa, pb, count, gain):
    """Retrospective control with the exact two unobserved output norms."""
    a = gain**2 * dot(left, left) - dot(pa[:count], pa[:count])
    b = gain**2 * dot(right, right) - dot(pb[:count], pb[:count])
    assert a >= 0 and b >= 0
    known = 2 * dot(pa[:count], pb[:count])
    radius = 2 * ceil_sqrt(a * b)
    return known - radius, known + radius, known


def work(nodes, edges, source_width, pilots):
    return dict(moment_products=(nodes + edges) * source_width,
                pilot_products=nodes * pilots * source_width,
                combining_products=edges * pilots)


def ledger(nodes, edges, source_width, reference_products, counts):
    """Necessary ideal service budgets for a bounded-rate separate station."""
    records = []
    for pilots in counts:
        components = work(nodes, edges, source_width, pilots)
        total = sum(components.values())
        cases = []
        for rate, slack in product((128, 512, 2048), (0, 16, 64, 256)):
            ticks = -(-total // rate)
            cases.append(dict(products_per_tick=rate, window_ticks=slack, lower_ticks=ticks,
                              can_fit_service_bound=ticks <= slack))
        records.append(dict(lanes=pilots, reference_products=reference_products,
                            total_products=total, components=components, service=cases))
    return records
