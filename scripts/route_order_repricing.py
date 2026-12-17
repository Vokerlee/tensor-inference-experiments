"""Reprice banked joint schedules using separate recorded resource counts."""

from dataclasses import replace
from itertools import product

from route_order_catalog import apply_costs, compile_catalog
from route_order_oracle import check_trace, error_of, event_reference


PRICES = ((1, 1, 1, 1), (1, 8, 1, 1), (8, 1, 1, 1), (1, 1, 16, 1))


def reprice(coord, rates):
    _, _, _, issues, rhs, inverse, switches = coord
    assert rhs % 256 == 0
    return sum(a * b for a, b in zip((issues, rhs // 256, inverse, switches), rates, strict=True))


def fixed_frontier(group, service, predecessors, unary, edges):
    compiled = compile_catalog(group, predecessors, service)
    uniform = {labels: options for labels, options in compiled["catalog"].items() if len(set(labels)) == 1}
    return apply_costs(dict(catalog=uniform), unary, edges)


def enrich(trace, service, group, unary, edges):
    order, selected = map(tuple, zip(*trace, strict=True))
    labels = [None] * (max(group) + 1)
    for vertex, mode in zip(order, selected, strict=True):
        assert labels[group[vertex]] in (None, mode)
        labels[group[vertex]] = mode
    finish, effort, resources = event_reference(order, labels, group, service)
    return (finish, error_of(labels, unary, edges), effort, *resources), trace


def study(group, preds, model, norm, unary, edges):
    model = replace(model, account_resources=True)
    full = apply_costs(compile_catalog(group, preds, model), unary, edges)
    check_trace(dict(frontier=full), group, preds, model, unary, edges)
    nominal = apply_costs(compile_catalog(group, preds, replace(model, account_resources=False)), unary, edges)
    reconstructed = tuple(enrich(trace, model, group, unary, edges) for _, trace in nominal)
    uniform = fixed_frontier(group, model, preds, unary, edges)
    tests = []
    for divisor, rates in product((64, 128, 256), PRICES):
        targets = [coord[0] for coord, _ in uniform if coord[1] * divisor**2 <= norm]
        if not targets:
            continue
        deadline = min(targets)

        def best(options):
            rows = ((reprice(coord, rates), coord, trace) for coord, trace in options
                    if coord[0] <= deadline and coord[1] * divisor**2 <= norm)
            return min(rows, default=None)

        price_aware, nominal_only, fixed = best(full), best(reconstructed), best(uniform)
        assert price_aware is not None and fixed is not None and nominal_only is not None
        assert price_aware[0] <= min(fixed[0], nominal_only[0])
        tests.append(dict(divisor=divisor, rates=rates, deadline=deadline, resource=price_aware,
                          scalar=nominal_only, fixed=fixed))
    return dict(frontier=len(full), scalar_frontier=len(nominal), tests=tests)
