"""Optimize infinite sequences of certified convolution actions."""

import argparse
from fractions import Fraction
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import zipfile

from conv_cohort_service import EMPTY, advance, cohorts, prepared_plan
from conv_format_lifetimes import frozen, records
from conv_periodic_cohort_service import signature


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-controlled-cohort-cycles-20261216/protocol.json"


def document(spec, name):
    return json.loads(frozen(spec, name))


def inputs(spec):
    verified = document(spec, "periodic_optimum_protocol")
    periodic = document(verified, "periodic_protocol")
    cohort = document(periodic, "cohort_protocol")
    tiles = records(frozen(cohort, "tile_evidence"))
    assert tiles["protocol_sha256"] == cohort["tile_protocol_sha256"]
    with zipfile.ZipFile(BytesIO(frozen(spec, "periodic_optimum_evidence"))) as box:
        summary = json.loads(gzip.decompress(box.read("summary.json.gz")))
    assert summary["protocol_sha256"] == spec["periodic_optimum_protocol_sha256"]
    return cohorts(tiles["cases"], cohort["cohort_size"]), summary["cohorts"], cohort["choices"]


def lift(state, interval):
    """Choose one legal origin for a normalized boundary state."""
    prep, next_launch, commits, matrix, returned, receiver, matrices, results = state
    epoch = interval + 1
    return (epoch, epoch + prep, epoch + next_launch - interval,
            tuple(epoch + value for value in commits), epoch + matrix, epoch + returned,
            epoch + receiver, tuple(epoch + value for value in matrices),
            tuple((epoch + value, size) for value, size in results))


def reachable(group, limits, rate, cap, modes):
    plans = [{name: prepared_plan(tile, name) for name in modes} for tile in group]
    args = limits[0], rate[2], rate[1]
    initial = (0, signature(EMPTY, *args))
    nodes, index, edges, parents = [initial], {initial: 0}, [], [-1]
    for node, (phase, relative) in enumerate(nodes):
        current = lift(relative, rate[1])
        outgoing = []
        for name in modes:
            following, _ = advance(current, plans[phase][name], limits, rate)
            successor = ((phase + 1) % len(group), signature(following, *args))
            if successor not in index:
                if len(nodes) == cap:
                    return None
                index[successor] = len(nodes)
                nodes.append(successor)
                parents.append(node)
            outgoing.append((index[successor], following[0] - current[0], name))
        edges.append(outgoing)
    return nodes, edges, parents


def components(edges):
    """Return mutually reachable components by two depth-first traversals."""
    successors = [tuple({target for target, _, _ in row}) for row in edges]
    reversed_edges = [[] for _ in edges]
    for source, row in enumerate(successors):
        for target in row:
            reversed_edges[target].append(source)
    finish, visited = [], set()
    for start in range(len(edges)):
        if start in visited:
            continue
        visited.add(start)
        stack = [(start, iter(successors[start]))]
        while stack:
            source, iterator = stack[-1]
            target = next(iterator, None)
            if target is None:
                finish.append(source)
                stack.pop()
            elif target not in visited:
                visited.add(target)
                stack.append((target, iter(successors[target])))
    assigned = set()
    for root in reversed(finish):
        if root in assigned:
            continue
        items = [root]
        assigned.add(root)
        for node in items:
            for origin in reversed_edges[node]:
                if origin not in assigned:
                    assigned.add(origin)
                    items.append(origin)
        yield items


def karp(group, edges):
    """Karp's path-length formula inside one strongly connected component."""
    size = len(group)
    position = {node: index for index, node in enumerate(group)}
    if size == 1:
        return min((Fraction(weight) for target, weight, _ in edges[group[0]] if target == group[0]),
                   default=None)
    local = [(origin, position[target], weight) for origin, node in enumerate(group)
             for target, weight, _ in edges[node] if target in position]
    history = [[0] + [None] * (size - 1)]
    for _ in group:
        last, current = history[-1], [None] * size
        for source, target, weight in local:
            if last[source] is not None:
                value = last[source] + weight
                if current[target] is None or value < current[target]:
                    current[target] = value
        history.append(current)
    return min(max(Fraction(value - history[k][node], size - k)
                   for k in range(size) if history[k][node] is not None)
               for node, value in enumerate(history[-1]) if value is not None)


def certify(edges):
    mean = min(value for component in components(edges)
               if (value := karp(component, edges)) is not None)
    distance = [0] * len(edges)
    weighted = [(source, target, weight * mean.denominator - mean.numerator)
                for source, row in enumerate(edges) for target, weight, _ in row]
    for _ in edges:
        changed = False
        for source, target, weight in weighted:
            if distance[target] > distance[source] + weight:
                distance[target] = distance[source] + weight
                changed = True
        if not changed:
            break
    else:
        raise AssertionError("cycle mean does not admit a feasible potential")

    tight = [[(i, target) for i, (target, weight, _) in enumerate(row)
              if distance[source] + weight * mean.denominator - mean.numerator == distance[target]]
             for source, row in enumerate(edges)]
    color = [0] * len(edges)
    for node in range(len(edges)):
        if color[node]:
            continue
        stack = [(node, iter(tight[node]))]
        trail = []
        color[node] = 1
        while stack:
            source, iterator = stack[-1]
            edge = next(iterator, None)
            if edge is None:
                color[source] = 2
                stack.pop()
                if trail:
                    trail.pop()
                continue
            index, target = edge
            if color[target] == 1:
                begin = next(k for k, item in enumerate(stack) if item[0] == target)
                return dict(mean=list(mean.as_integer_ratio()), potential=distance,
                            cycle=[*trail[begin:], [source, index]])
            if color[target] == 0:
                color[target] = 1
                trail.append([source, index])
                stack.append((target, iter(tight[target])))
    raise AssertionError("missing tight cycle")


def evaluate(group, before, modes, cap):
    results = []
    for row in before["settings"]:
        limits, rate = row["limits"], row["rate"]
        scheme = reachable(group, limits, rate, cap, modes)
        if scheme is None:
            results.append(dict(limits=limits, rate=rate, open=True))
            continue
        nodes, edges, parents = scheme
        cert = certify(edges)
        best = row["optimum"]
        assert Fraction(*cert["mean"]) <= Fraction(best["drift"],
                                                    (best["end"] - best["start"]) * len(group))
        results.append(dict(limits=limits, rate=rate, nodes=nodes, edges=edges, parents=parents,
                            **cert))
    return dict(keys=before["keys"], family=before["family"], settings=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    groups, before, modes = inputs(spec)
    result = [evaluate(group, row, modes, spec["state_limit"])
              for group, row in zip(groups, before, strict=True)]
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cohorts=result)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print("Searched reachable service states in", len(result), "cohorts", flush=True)


if __name__ == "__main__":
    main()
