"""Price a grouped attention observer at its first differing preparation."""

from collections import Counter, defaultdict, deque
from hashlib import sha256
from itertools import product
from math import ceil
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

from audit_attention_shared_staging import prepare_graph


ROOT = Path(__file__).resolve().parents[1]
TIMING = dict(lhs_ticks=1, panel_ticks=128, return_ticks=2)


def archive(name):
    root = ROOT / "reports" / "statistics" / ("2026-12-16-" + name)
    archive_path = root / "evidence.zip"
    payload = archive_path.read_bytes()
    manifest = json.loads((root / "index.json").read_text())
    assert any(r["archive"] == archive_path.name and r["sha256"] == sha256(payload).hexdigest()
               for r in manifest["files"])
    with ZipFile(archive_path) as z:
        return json.loads(gzip.decompress(z.read("summary.json.gz")))


def graph_for(actions, ticks):
    trace = []
    resident = None
    for action, row, *rest in actions:
        if action == "P":
            packet, keep = rest
            assert keep in (packet, resident)
            trace.append((row, packet != resident))
            resident = keep
    arcs, costs, issues, returns = prepare_graph(trace, 2, ticks, TIMING)
    p = r = 0
    prev = None
    for action, *_ in actions:
        if action == "P":
            node = action, p
            p += 1
        else:
            assert action == "R"
            node = action, r
            r += 1
        if prev is not None:
            arcs.append((prev, node, costs[prev]))
        prev = node
    assert (p, r) == (issues, returns)
    return arcs, costs, prev


def simulate(graph, gate, ready):
    arcs, costs, end = graph
    incoming, outgoing, start = Counter(), defaultdict(list), {}
    for a, b, delay in arcs:
        incoming[b] += 1
        outgoing[a].append((b, delay))
        start[a] = start[b] = 0
    if gate is not None:
        start[gate] = ready
    queue = deque(v for v in start if not incoming[v])
    visited = 0
    while queue:
        node = queue.popleft()
        visited += 1
        for successor, delay in outgoing[node]:
            start[successor] = max(start[successor], start[node] + delay)
            incoming[successor] -= 1
            if not incoming[successor]:
                queue.append(successor)
    assert visited == len(start)
    return start[end] + costs[end], start


def longest_common(left, right):
    count = 0
    for a, b in zip(left, right):
        if a != b:
            break
        count += 1
    return count


def plans(record, fallback):
    ticks = record["ticks"]
    catalog = fallback["catalog"]
    exact = [
        (mode, row, tuple(catalog[packet[0]]), tuple(catalog[packet[1]]) if packet[1] >= 0 else None) if mode == "P" else (mode, row)
        for mode, row, *packet in fallback["actions"]
    ]
    reference_graph = graph_for(exact, ticks)
    reference, reference_starts = simulate(reference_graph, None, 0)
    assert reference == fallback["done"] == record["baselines"][1], (reference, fallback["done"], record["baselines"][1])
    result = []
    for path, bounds in record["paths"]:
        if not all(row[-1] <= limit for row, limit in zip(bounds, record["limits"], strict=True)):
            continue
        path = list(map(tuple, path))
        chosen = [("P", row, packet, packet) for packet in path for row in (0, 1)] + [("R", 0), ("R", 1)]
        if chosen == exact:
            continue
        common = longest_common(exact, chosen)
        if common == min(len(exact), len(chosen)):
            continue
        # The first diverging link action in these two-row calendars is
        # either a preparation or a return. Both are irrevocable for
        # this fixed trace. Record its corresponding graph node.
        def gate_node(actions):
            mode = actions[common][0]
            return mode, sum(a[0] == mode for a in actions[:common])

        left_gate, right_gate = gate_node(exact), gate_node(chosen)
        candidate_graph = graph_for(chosen, ticks)
        fastest, _ = simulate(candidate_graph, None, 0)
        if fastest >= reference:
            continue
        observed = {(row, packet) for action, row, packet, _ in chosen[:-2] if packet[2] == "direct"}
        selected = {(a[1], a[2]) for a in chosen[:common] if a[0] == "P"}
        # Every previously selected common packet is identical by
        # construction. Only the unresolved narrow spans need scanning
        # for selection of this predeclared candidate.
        lane_count = sum(end - start for _, (start, end, _) in observed - selected)
        bytes_retained = 2 * lane_count
        for rate in (16, 128):
            ready = ceil(lane_count / rate)
            accepted, _ = simulate(candidate_graph, right_gate, ready)
            rejected, _ = simulate(reference_graph, left_gate, ready)
            result.append(dict(
                path=path, common_actions=common, observation_lanes=lane_count,
                retained_bytes=bytes_retained, rate=rate, ready=ready,
                nominal=fastest, accept=accepted, reject=rejected, fallback=reference,
                stronger_offline=record["baselines"][2],
                first_fallback_action=reference_starts[left_gate],
            ))
    return result


def main():
    guards = archive("attention-common-path-guard")
    original = archive("attention-joint-packets")
    key = lambda row: (tuple(row["head"]), tuple(row["pair"]), row["k"], row["ticks"])
    origins = {key(row): row for row in original["high_resolution"]}
    cases = []
    assert len(guards["cases"]) == len(origins) == 36
    for row in guards["cases"]:
        origin = origins[key(row)]
        candidates = plans(row, origin["restricted"])
        cases.append(dict(head=row["head"], pair=row["pair"], k=row["k"], ticks=row["ticks"],
                          candidates=candidates))
    table = []
    for capacity, rate in product((1024, 4096), (16, 128)):
        opportunities = []
        for index, case in enumerate(cases):
            accepted = [
                p for p in case["candidates"]
                if p["rate"] == rate and p["retained_bytes"] <= capacity
                and p["reject"] <= p["fallback"] and p["accept"] < p["fallback"]
            ]
            if accepted:
                choice = min(accepted, key=lambda p: (p["accept"], p["retained_bytes"]))
                opportunities.append(dict(case=index, **choice))
        table.append(dict(cap=capacity, lanes_per_tick=rate, witnesses=opportunities))
    print(json.dumps(dict(cases=cases, table=table), indent=2))


if __name__ == "__main__":
    main()
