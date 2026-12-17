"""Compile kept/zero site error costs at a fixed numerical receiver."""

from itertools import product
from math import fsum, isclose

from ltx_partial_tile_accuracy import POINTS, VECTORS, receive


FULL = (1 << len(POINTS)) - 1
SITE_INDEX = {site: i for i, site in enumerate(POINTS)}
ROUTES = ("direct", "winograd")


def admits(error, reference_energy, divisor):
    return error * divisor**2 <= reference_energy


def kept_sites(mask):
    return tuple(site for i, site in enumerate(POINTS) if mask & (1 << i))


def project(mask, group):
    return sum(int(bool(mask & (1 << SITE_INDEX[site]))) << i for i, site in enumerate(group))


def replace_sites(vector, keep):
    return {site: row if keep & (1 << SITE_INDEX[site]) else (0.0,) * len(row)
            for site, row in vector.items()}


def squared_norm(values):
    return fsum(value * value for value in values)


def error_energy(reference, observed):
    return squared_norm(observed_value - reference_value
                        for reference_value, observed_value in zip(reference, observed, strict=True))


def compile_receiver(tile, receiver):
    """Return original energy plus unary/binary error tables per route."""
    reference, *routes = tile
    groups = VECTORS[receiver]
    relu = receiver.startswith("relu")
    zero = (0.0,) * len(reference[POINTS[0]])
    energy_terms = []
    terms = [[] for _ in routes]
    for group in groups:
        truth = receive(reference, group, relu)
        energy_terms.append(squared_norm(truth))
        for route, output in enumerate(routes):
            costs = []
            for assignment in range(1 << len(group)):
                vector = {site: output[site] if assignment & (1 << i) else zero
                          for i, site in enumerate(group)}
                costs.append(error_energy(truth, receive(vector, group, relu)))
            terms[route].append(tuple(costs))
    costs = tuple(tuple(fsum(term[project(mask, group)] for term, group in zip(table, groups, strict=True))
                        for mask in range(FULL + 1)) for table in terms)
    total = fsum(energy_terms)
    assert all(table[0] == total for table in costs)
    return total, costs


def direct_check(tile, receiver, expected):
    reference, *routes = tile
    groups = VECTORS[receiver]
    relu = receiver.startswith("relu")
    truth = tuple(receive(reference, group, relu) for group in groups)
    energy, errors = expected
    assert energy == fsum(squared_norm(group) for group in truth)
    for route, mask in product(range(len(routes)), range(FULL + 1)):
        output = replace_sites(routes[route], mask)
        scores = [error_energy(ref, receive(output, group, relu))
                  for group, ref in zip(groups, truth, strict=True)]
        assert isclose(errors[route][mask], fsum(scores), rel_tol=1e-14, abs_tol=0.0)


def controls():
    reference = {site: (float(j), 1.0, -2.0) for j, site in enumerate(POINTS)}
    direct = {site: (float(j - 1), -0.5, 2.0) for j, site in enumerate(POINTS)}
    winograd = {site: (float(j + 2), 3.0, -1.0) for j, site in enumerate(POINTS)}
    tile = (reference, direct, winograd)
    for receiver in VECTORS:
        direct_check(tile, receiver, compile_receiver(tile, receiver))
    # Dropping one endpoint of a pair can increase contrast error even
    # when dropping both restores its zero-reference difference.
    equal = dict.fromkeys(POINTS, (2.0,))
    energy, (edge_cost, _) = compile_receiver((equal, equal, equal), "x-contrast")
    assert energy == 0.0 and edge_cost[0] == edge_cost[3] == edge_cost[15] == 0.0
    assert edge_cost[1] == edge_cost[2] == 4.0
    assert not admits(edge_cost[1], energy, 16) and admits(edge_cost[0], energy, 16)
    return len(VECTORS) * len(ROUTES) * (FULL + 1)
