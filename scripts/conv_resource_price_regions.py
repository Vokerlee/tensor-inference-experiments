"""Certify a resource-price envelope at the best modeled convolution throughput."""

import argparse
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import combinations
import json
from math import lcm
from pathlib import Path

from conv_controlled_cohort_cycles import certify, components, document
from conv_throughput_resource_optima import inputs, primary_edges, work


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-resource-price-regions-20261216/protocol.json"
TRIANGLE = tuple(tuple(Fraction(i == j) for j in range(3)) for i in range(3))


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def subtract(left, right):
    return tuple(a - b for a, b in zip(left, right, strict=True))


def clip(polygon, difference):
    """Keep the closed half-plane where this profile is at least as cheap."""
    clipped = []
    for left, right in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        a, b = dot(left, difference), dot(right, difference)
        if a <= 0:
            clipped.append(left)
        if (a < 0 < b) or (b < 0 < a):
            clipped.append(tuple((a * y - b * x) / (a - b)
                                 for x, y in zip(left, right, strict=True)))
    return tuple(clipped)


def regions(profiles):
    for profile in sorted(profiles):
        polygon = TRIANGLE
        for other in profiles:
            if other != profile:
                polygon = clip(polygon, subtract(profile, other))
        if polygon:
            yield profile, polygon


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def checked_vertices(profile, profiles):
    """Construct the same polygon independently by intersecting its constraints."""
    borders = [tuple(-x for x in vertex) for vertex in TRIANGLE]
    borders.extend(subtract(profile, other) for other in profiles if other != profile)
    vertices = set()
    for left, right in combinations(borders, 2):
        ray = cross(left, right)
        total = sum(ray)
        if total:
            point = tuple(value / total for value in ray)
            if all(dot(point, border) <= 0 for border in borders):
                vertices.add(point)
    return vertices


def area(polygon):
    """Fraction of the whole price triangle occupied by the polygon."""
    return abs(sum(a[0] * b[1] - a[1] * b[0]
                   for a, b in zip(polygon, polygon[1:] + polygon[:1], strict=True)))


def at(oracle, point):
    scale = lcm(*(value.denominator for value in point))
    return [[(target, int(scale * dot(point, counts)), mode)
             for target, counts, mode in row] for row in oracle], scale


def cycle_profile(oracle, certificate):
    cycle = certificate["cycle"]
    vectors = [oracle[source][index][1] for source, index in cycle]
    return tuple(Fraction(sum(column), len(cycle)) for column in zip(*vectors, strict=True))


def priced(oracle, point):
    graph, scale = at(oracle, point)
    proof = certify(graph)
    return dict(**proof, cost=str(Fraction(*proof["mean"]) / scale))


def verify_price(oracle, point, proof):
    graph, scale = at(oracle, point)
    n, d = proof["mean"]
    h = proof["potential"]
    assert len(h) == len(graph) and d > 0
    for source, row in enumerate(graph):
        assert all(h[target] <= h[source] + w * d - n for target, w, _ in row)
    cycle = proof["cycle"]
    assert cycle
    for (source, index), (following, _) in zip(cycle, cycle[1:] + cycle[:1], strict=True):
        target, weight, _ = graph[source][index]
        assert target == following and h[target] == h[source] + weight * d - n
    cost = Fraction(proof["cost"])
    assert cost == Fraction(n, d * scale) == dot(point, cycle_profile(oracle, proof))
    return cost


def restrict(oracle, winograd):
    graph = [[edge for edge in row if (edge[2] == "winograd") == winograd] for row in oracle]
    cyclic = any(len(group) > 1 or any(target == group[0] for target, _, _ in graph[group[0]])
                 for group in components(graph))
    return graph if cyclic else None


def inside(polygon):
    return tuple(sum(values) / len(polygon) for values in zip(*polygon, strict=True))


def strings(point):
    return list(map(str, point))


def rationals(values):
    return tuple(map(Fraction, values))


def solve(oracle):
    cache = {}

    def oracle_at(point):
        if point not in cache:
            cache[point] = priced(oracle, point)
        return cache[point]

    profiles = {cycle_profile(oracle, oracle_at(point)) for point in TRIANGLE}
    while True:
        discovered = set()
        for profile, polygon in regions(profiles):
            for point in polygon:
                proof = oracle_at(point)
                if Fraction(proof["cost"]) < dot(point, profile):
                    discovered.add(cycle_profile(oracle, proof))
        if not discovered:
            break
        assert not discovered & profiles
        profiles.update(discovered)
    pure_graphs = [restrict(oracle, family) for family in (False, True)]
    cells = []
    for profile, polygon in regions(profiles):
        if not area(polygon):
            continue
        sample = inside(polygon)
        pure = [priced(graph, sample) if graph is not None else None for graph in pure_graphs]
        cells.append(dict(profile=strings(profile), polygon=list(map(strings, polygon)),
                          vertices=[oracle_at(point) for point in polygon], pure=pure,
                          witness=oracle_at(sample)))
    return dict(profiles=list(map(strings, sorted(profiles))), cells=cells)


def check(oracle, result):
    profiles = [rationals(profile) for profile in result["profiles"]]
    pure_graphs = [restrict(oracle, family) for family in (False, True)]
    coverage, strictly_mixed = Fraction(0), Fraction(0)
    cells = set()
    for cell in result["cells"]:
        profile = rationals(cell["profile"])
        assert profile in profiles and profile not in cells
        cells.add(profile)
        polygon = tuple(map(rationals, cell["polygon"]))
        assert set(polygon) == checked_vertices(profile, profiles)
        surface = area(polygon)
        assert surface > 0
        coverage += surface
        for point, proof in zip(polygon, cell["vertices"], strict=True):
            assert verify_price(oracle, point, proof) == dot(point, profile)
        sample = inside(polygon)
        best = verify_price(oracle, sample, cell["witness"])
        assert best == dot(sample, profile)
        pure = []
        for graph, proof in zip(pure_graphs, cell["pure"], strict=True):
            assert (graph is None) == (proof is None)
            if proof is not None:
                bound = verify_price(graph, sample, proof)
                assert bound >= best
                pure.append(bound)
        if not pure or min(pure) > best:
            strictly_mixed += surface
    assert coverage == 1
    return dict(mixed_area=str(strictly_mixed), pure_available=[g is not None for g in pure_graphs])


def scenarios(spec):
    groups, _, graphs = inputs(document(spec, "base_protocol"))
    for group, graph in zip(groups, graphs, strict=True):
        assert [tile["key"] for tile in group] == graph["keys"]
        for item in graph["settings"]:
            tight = primary_edges(item)
            assert "open" not in item
            yield dict(keys=graph["keys"], family=graph["family"], limits=item["limits"],
                       rate=item["rate"], time=item["mean"]), [
                [(target, work(group[node[0]]["plans"][mode]), mode) for target, mode in row]
                for node, row in zip(item["nodes"], tight, strict=True)
            ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    digest = sha256(protocol).hexdigest()
    evidence = args.directory / "regions.json.gz"
    if args.verify:
        payload = json.loads(gzip.decompress(evidence.read_bytes()))
        assert payload["protocol_sha256"] == digest
        checked = []
        for (identity, graph), case in zip(scenarios(json.loads(protocol)), payload["cases"], strict=True):
            assert case["identity"] == identity
            checked.append(check(graph, case["result"]))
        summary = dict(cases=len(checked), by_case=checked)
        (args.directory / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Verified the complete price regions of {len(checked)} service settings", flush=True)
    else:
        cases = [dict(identity=identity, result=solve(graph))
                 for identity, graph in scenarios(json.loads(protocol))]
        args.directory.mkdir(parents=True, exist_ok=False)
        data = json.dumps(dict(protocol_sha256=digest, cases=cases), separators=(",", ":"))
        evidence.write_bytes(gzip.compress(data.encode() + b"\n", mtime=0))
        print(f"Solved the resource-price envelopes of {len(cases)} service settings", flush=True)


if __name__ == "__main__":
    main()
