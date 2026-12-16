"""Synthesize operand prefetch sets with two successive reveals."""

import argparse
from functools import lru_cache
import gzip
from itertools import combinations, product
import json
from pathlib import Path

from native_cohort_work import matching_certificate


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/causal-operand-recourse-20261216/protocol.json"
GROUPINGS = ("left", "checker", "mixed")


def operands(spec):
    a, b = spec["paired_left"], spec["paired_right"]
    universe = tuple(product(range(a), range(a, a + b)))
    for mask, label, middle in product(range(1 << len(universe)), GROUPINGS, spec["intermediate_slots"]):
        labels = {
            "left": lambda u, v: u,
            "checker": lambda u, v: (u + v - a) % 2,
            "mixed": lambda u, v: (u + 2 * (v - a)) % 3,
        }
        partition = {}
        for i, (u, v) in enumerate(universe):
            if mask & (1 << i):
                group = labels[label](u, v)
                partition.setdefault(group, []).append((u, v))
        groups = [partition[j] for j in sorted(partition)]
        yield dict(mask=mask, grouping=label, middle=middle), a + b, groups


def reductions(spec):
    count = spec["reduction_vertices"]
    edges = tuple(combinations(range(count), 2))
    for mask in range(1 << len(edges)):
        demands = [(u, v) for i, (u, v) in enumerate(edges) if mask & (1 << i)]
        groups = [[(u, count + 2 * i), (v, count + 2 * i + 1)] for i, (u, v) in enumerate(demands)]
        yield mask, count, demands, groups


def intervals(spec):
    n = spec["small_interval_operands"]
    windows = [(a, b, q) for a in range(n) for b in range(a + 1, n + 1) for q in range(1, b - a + 1)]
    for index, pair in enumerate(combinations(windows, 2)):
        yield dict(family="small", index=index), n, list(pair)
    n = spec["stream_operands"]
    for width, step, mode in product(spec["stream_windows"], spec["stream_steps"], ("one", "half", "alternating")):
        ranges = []
        for i, a in enumerate(range(0, n - width + 1, step)):
            deficit = {"one": 1, "half": (width + 1) // 2, "alternating": 1 if i % 2 else width - 1}[mode]
            ranges.append((a, a + width, deficit))
        yield dict(family="stream", width=width, step=step, quota=mode), n, ranges


def packed(vertices):
    return sum(1 << v for v in set(vertices))


def paired_cover(count, edges):
    cert = matching_certificate(count, [(u, v, 1) for u, v in edges])
    assert cert["bipartite"] and len(cert["matching"]) == len(cert["cover"])
    return cert


def synthesize(count, groups, middle):
    @lru_cache(maxsize=None)
    def residual(group, prefix):
        edges = [(u, v) for u, v in groups[group] if packed((u, v)) & prefix == 0]
        return paired_cover(count, edges)

    @lru_cache(maxsize=None)
    def search(prefix, remaining):
        covers = []
        for i in range(len(groups)):
            cert = residual(i, prefix)
            if len(cert["matching"]) <= middle:
                covers.append(cert["cover"])
                continue
            match = cert["matching"][:middle + 1]
            if not remaining:
                return None, [i, match, []]
            branches = []
            for v in sorted({v for pair in match for v in pair}):
                result, rejection = search(prefix | (1 << v), remaining - 1)
                if result is not None:
                    return result, None
                branches.append(rejection)
            return None, [i, match, branches]
        return [prefix, covers], None

    lower = max((len(residual(i, 0)["matching"]) for i in range(len(groups))), default=0) - middle
    no_middle = paired_cover(count, sorted({edge for group in groups for edge in group}))
    prior = None
    for budget in range(max(0, lower), len(no_middle["cover"]) + 1):
        witness, proof = search(0, budget)
        if witness is not None:
            if budget and prior is None:
                _, prior = search(0, budget - 1)
            return dict(budget=budget, witness=witness, rejection=prior, isolated_lower=max(0, lower),
                        late_only=no_middle["cover"])
        prior = proof
    raise AssertionError("The cover without recourse gives a feasible upper bound")


def prefetch_reduced(count, demands):
    for size in range(count + 1):
        for prefix in combinations(range(count), size):
            mask = packed(prefix)
            if all(packed(edge) & mask for edge in demands):
                return list(prefix)
    raise AssertionError("The full activation set covers every pair")


def interval_prefix(n, ranges):
    # Distances anchor minimum prefix counts X_i through X_v >= X_u + w.
    edges = [(i, i + 1, 0) for i in range(n)] + [(i + 1, i, -1) for i in range(n)] + list(ranges)
    distance = [-n - 1] * (n + 1)
    distance[0] = 0
    paths = [()] * (n + 1)
    for _ in range(n):
        changed = False
        for k, (u, v, weight) in enumerate(edges):
            candidate = distance[u] + weight
            if distance[u] >= 0 and candidate > distance[v]:
                distance[v] = candidate
                paths[v] = (*paths[u], k)
                changed = True
        if not changed:
            break
    assert distance[0] == 0
    assert all(distance[v] >= distance[u] + weight for u, v, weight in edges)
    selected = [j for j in range(n) if distance[j] < distance[j + 1]]
    return dict(selected=selected, path=paths[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    spec = json.loads(PROTOCOL.read_bytes())
    assert spec["late_slots"] == 1
    typed = [[key, synthesize(count, groups, key["middle"])] for key, count, groups in operands(spec)]
    reduced = [[mask, prefetch_reduced(count, edges)] for mask, count, edges, _ in reductions(spec)]
    ordered = [[key, interval_prefix(n, windows)] for key, n, windows in intervals(spec)]
    payload = json.dumps(dict(typed=typed, reduced=reduced, intervals=ordered), separators=(",", ":"))
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json.gz").write_bytes(gzip.compress(payload.encode(), mtime=0))
    print(json.dumps({"typed": len(typed), "reduced": len(reduced), "intervals": len(ordered)}), flush=True)


if __name__ == "__main__":
    main()
