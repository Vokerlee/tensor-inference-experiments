"""Find inclusion-minimal deletions that lower a periodic throughput bound."""

import argparse
from collections import Counter, deque
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from conv_credit_cycle_bound import PROTOCOL, ROOT, controls, cycle_certificate, encode, periodic_edges


BASELINE = ROOT / "reports/statistics/2026-12-16-conv-credit-cycle-bound/evidence.zip"
GROUPS = ("raw_source", "result_arena", "converter", "prepared_lhs", "pending_return")
ALL = (1 << len(GROUPS)) - 1
EDGE_GROUPS = {
    ("matrix", "read"): 1,
    ("R", "reserve"): 2,
    ("vector", "reserve"): 2,
    ("cast_commit", "cast_launch"): 4,
    ("issue_start", "input_ready"): 8,
    ("R", "issue_start"): 16,
    ("local_plane", "issue_start"): 16,
}


def baseline():
    with ZipFile(BASELINE) as archive:
        return json.loads(gzip.decompress(archive.read("summary.json.gz")))


def acyclic(size, edges, mask):
    successors = [[] for _ in range(size)]
    indegree = [0] * size
    for src, dst, group in edges:
        if not group & mask:
            successors[src].append(dst)
            indegree[dst] += 1
    ready = deque(node for node, degree in enumerate(indegree) if not degree)
    remaining = size
    while ready:
        remaining -= 1
        for dst in successors[ready.popleft()]:
            indegree[dst] -= 1
            if not indegree[dst]:
                ready.append(dst)
    return remaining == 0


def analyze(events, edges, certificate):
    size = len(events)
    ratio = Fraction(*certificate["relaxed"])
    potential = certificate["potential"]
    link = certificate["shared_work"]
    groups = [EDGE_GROUPS.get((events[src].kind, events[dst].kind), 0) for src, dst, _, _ in edges]
    tight = [(src, dst, group) for (src, dst, weight, delay), group in zip(edges, groups, strict=True)
             if weight * ratio.denominator - delay * ratio.numerator == potential[dst] - potential[src]]
    cuts = {mask for mask in range(1, ALL + 1) if acyclic(size, tight, mask)}
    assert not acyclic(size, tight, 0)
    minimal = [mask for mask in sorted(cuts)
               if all((mask ^ (1 << i)) not in cuts for i in range(len(GROUPS)) if (1 << i) & mask)]
    quantified = {}
    for mask in sorted(set(minimal) | {ALL}):
        if mask not in cuts:
            continue
        retained = [edge for edge, group in zip(edges, groups, strict=True) if not group & mask]
        reduced, cycle, times, _ = cycle_certificate(retained, size)
        assert reduced < ratio
        quantified[str(mask)] = {"ratio": encode(reduced), "potential": times, "cycle": cycle}
    return {
        "group_edges": [groups.count(1 << i) for i in range(len(GROUPS))],
        "cut_masks": sorted(cuts),
        "minimal_masks": minimal,
        "tight_edges": len(tight),
        "link_hides_change": link >= ratio and bool(cuts),
        "quantified": quantified,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    spec, parent = json.loads(raw), baseline()
    assert sha256(raw).hexdigest() == parent["protocol_sha256"]
    periodic = json.loads((ROOT / spec["periodic_protocol"]).read_bytes())
    counts = Counter()
    result = []
    for (setup, program, _), row in zip(controls(spec), parent["cases"], strict=True):
        assert list(setup) == row["setup"]
        events, _, edges = periodic_edges(program, spec["tiles_per_input_pattern"], periodic["token_ticks"])
        record = analyze(events, edges, row["certificate"])
        result.append(dict(setup=row["setup"], **record))
        counts["cases"] += 1
        counts["all_relaxed_drop"] += bool(record["cut_masks"])
        counts["link_hides_change"] += record["link_hides_change"]
        counts["joint_minimal_masks"] += sum(mask.bit_count() > 1 for mask in record["minimal_masks"])
        counts["quantified"] += len(record["quantified"])
    report = {"groups": GROUPS, "baseline_sha256": sha256(BASELINE.read_bytes()).hexdigest(),
              "counts": counts, "cases": result}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(json.dumps(report, sort_keys=True).encode(), mtime=0))
    print(json.dumps(counts, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
