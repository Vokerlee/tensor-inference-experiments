"""Check secondary service certificates without recalculating minimum means."""

import argparse
from collections import Counter, deque
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
import zipfile

from audit_conv_cohort_service import frozen_root, rebuild_cohorts
from audit_conv_controlled_cohort_cycles import validate_cycle


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-throughput-resource-optima-20261216/protocol.json"


def frozen_path(spec, field):
    path = ROOT / spec[field]
    assert sha256(path.read_bytes()).hexdigest() == spec[field + "_sha256"]
    return path


def prior_json(spec, field):
    return json.loads(frozen_path(spec, field).read_text())


def archived(spec, field, identity):
    with zipfile.ZipFile(frozen_path(spec, field)) as archive:
        record = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    assert record["protocol_sha256"] == identity
    return record["cohorts"]


def constrained(item, tiles):
    optimum = validate_cycle(item)
    scaled = optimum.denominator
    cost = optimum.numerator
    dual = item["potential"]
    rows = []
    for origin, actions in enumerate(item["edges"]):
        next_edges = []
        for target, ticks, action in actions:
            if dual[target] != dual[origin] + ticks * scaled - cost:
                continue
            phase = item["nodes"][origin][0]
            plan = tiles[phase]["plans"][action]
            costs = (sum(plan["duration"]), len(plan["jobs"]), len(plan["targets"]))
            next_edges.append((target, costs, action))
        rows.append(next_edges)
    return rows, optimum


def check_resource(edges, record, axis):
    optimal = Fraction(*record["mean"])
    potentials = record["potential"]
    assert len(potentials) == len(edges)
    n, d = optimal.as_integer_ratio()
    tight = set()
    for origin, row in enumerate(edges):
        for index, (node, costs, _) in enumerate(row):
            reduced = potentials[origin] + costs[axis] * d - n
            assert potentials[node] <= reduced
            if potentials[node] == reduced:
                tight.add((origin, index))
    cycle = record["cycle"]
    assert cycle
    counts = [0, 0, 0]
    modes = []
    for (node, index), (nxt, _) in zip(cycle, cycle[1:] + cycle[:1], strict=True):
        target, costs, mode = edges[node][index]
        assert target == nxt and (node, index) in tight
        counts = [a + b for a, b in zip(counts, costs, strict=True)]
        modes.append(mode)
    vector = tuple(Fraction(value, len(cycle)) for value in counts)
    assert vector[axis] == optimal and vector == tuple(Fraction(*pair) for pair in record["vector"])
    return optimal, tight, modes


def cyclic(edges, common):
    indegree = [0] * len(edges)
    outgoing = [[] for _ in edges]
    for node, branch in common:
        successor = edges[node][branch][0]
        outgoing[node].append(successor)
        indegree[successor] += 1
    queue = deque(i for i, count in enumerate(indegree) if count == 0)
    removed = 0
    while queue:
        node = queue.popleft()
        removed += 1
        for successor in outgoing[node]:
            indegree[successor] -= 1
            if not indegree[successor]:
                queue.append(successor)
    return removed != len(edges)


def work(tile, name):
    plan = tile["plans"][name]
    return (sum(plan["duration"]), len(plan["jobs"]), len(plan["targets"]))


def average(group, modes):
    assert len(group) == len(modes)
    return [Fraction(sum(costs), len(group)) for costs in
            zip(*(work(tile, name) for tile, name in zip(group, modes, strict=True)), strict=True)]


def check(report, spec):
    controlled = prior_json(spec, "controlled_protocol")
    fixed = prior_json(controlled, "periodic_optimum_protocol")
    periodic = prior_json(fixed, "periodic_protocol")
    cohort = prior_json(periodic, "cohort_protocol")
    tiles = rebuild_cohorts(frozen_root(cohort), cohort["cohort_size"])
    old = archived(controlled, "periodic_optimum_evidence", controlled["periodic_optimum_protocol_sha256"])
    proofs = archived(spec, "controlled_evidence", spec["controlled_protocol_sha256"])
    names = spec["resources"]
    totals = Counter()
    witnesses = {}
    for group, baseline, proof, audited in zip(tiles, old, proofs, report["cohorts"], strict=True):
        assert audited["keys"] == proof["keys"] == baseline["keys"] == [x["key"] for x in group]
        assert audited["family"] == proof["family"] == baseline["family"] == group[0]["family"]
        for item, initial, row in zip(proof["settings"], baseline["settings"], audited["settings"], strict=True):
            assert row["limits"] == item["limits"] == initial["limits"]
            assert row["rate"] == item["rate"] == initial["rate"]
            if item.get("open"):
                assert row.get("open")
                totals["open"] += 1
                continue
            edges, time = constrained(item, group)
            length = len(group)
            before = initial["optimum"]
            period = Fraction(before["drift"], length * (before["end"] - before["start"]))
            assert period == time
            previous = average(group, before["modes"])
            tied = [average(group, trial["modes"]) for trial in initial["candidates"]
                    if Fraction(trial["drift"], length * (trial["end"] - trial["start"])) == time]
            assert tied
            fixed_floors = [min(values) for values in zip(*tied, strict=True)]
            totals["settings"] += 1
            totals["tight_edges"] += sum(map(len, edges))
            common = None
            for axis, name in enumerate(names):
                option = row["options"][name]
                best, tight, modes = check_resource(edges, option, axis)
                common = tight if common is None else common & tight
                assert best <= fixed_floors[axis] <= previous[axis]
                totals[f"{name}/improve_representative"] += best < previous[axis]
                totals[f"{name}/improve_all_fixed"] += best < fixed_floors[axis]
                improvement = previous[axis] - best
                if improvement > Fraction(witnesses.get(name, {}).get("reduction", "0")):
                    witnesses[name] = dict(keys=audited["keys"], family=audited["family"], limits=row["limits"],
                                           rate=row["rate"], reduction=str(improvement), time=str(time),
                                           before=list(map(str, previous)), baseline=before["modes"],
                                           optimal_fixed_floor=str(fixed_floors[axis]),
                                           after=[str(Fraction(*pair)) for pair in option["vector"]],
                                           modes=modes)
            exists = cyclic(edges, common)
            assert row["simultaneous"] == exists
            totals["competing_resource_minima"] += not exists
    return dict(counts=dict(totals), witnesses=witnesses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    result = check(report, json.loads(protocol))
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
