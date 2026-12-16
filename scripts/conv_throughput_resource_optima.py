"""Optimize counted work on the fastest timed cycles, one resource at a time."""

import argparse
from fractions import Fraction
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import zipfile

from conv_cohort_service import cohorts
from conv_controlled_cohort_cycles import certify, components, document
from conv_format_lifetimes import frozen, records


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-throughput-resource-optima-20261216/protocol.json"


def stored_cohorts(spec, field, identity):
    with zipfile.ZipFile(BytesIO(frozen(spec, field))) as archive:
        root = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    assert root["protocol_sha256"] == identity
    return root["cohorts"]


def inputs(spec):
    controlled = document(spec, "controlled_protocol")
    fixed = document(controlled, "periodic_optimum_protocol")
    periodic = document(fixed, "periodic_protocol")
    cohort = document(periodic, "cohort_protocol")
    tiles = records(frozen(cohort, "tile_evidence"))
    assert tiles["protocol_sha256"] == cohort["tile_protocol_sha256"]
    return (cohorts(tiles["cases"], cohort["cohort_size"]),
            stored_cohorts(controlled, "periodic_optimum_evidence", controlled["periodic_optimum_protocol_sha256"]),
            stored_cohorts(spec, "controlled_evidence", spec["controlled_protocol_sha256"]))


def work(plan):
    return sum(plan["duration"]), len(plan["jobs"]), len(plan["targets"])


def primary_edges(item):
    n, d = item["mean"]
    h = item["potential"]
    return [
        [(target, mode) for target, ticks, mode in row if h[target] == h[source] + ticks * d - n]
        for source, row in enumerate(item["edges"])
    ]


def compatible_cycle(edges, certificates):
    allowed = []
    for origin, row in enumerate(edges[0]):
        options = []
        for index, (node, _, mode) in enumerate(row):
            compatible = True
            for graph, cert in zip(edges, certificates, strict=True):
                _, weight, _ = graph[origin][index]
                numerator, denominator = cert["mean"]
                h = cert["potential"]
                if h[node] != h[origin] + weight * denominator - numerator:
                    compatible = False
                    break
            if compatible:
                options.append((node, 1, mode))
        allowed.append(options)
    return any(len(component) > 1 or any(target == component[0] for target, _, _ in allowed[component[0]])
               for component in components(allowed))


def cycle_vector(certificate, edges, nodes, group):
    total = [0, 0, 0]
    for node, index in certificate["cycle"]:
        mode = edges[node][index][2]
        phase = nodes[node][0]
        total = [a + b for a, b in zip(total, work(group[phase]["plans"][mode]), strict=True)]
    return [list(Fraction(number, len(certificate["cycle"])).as_integer_ratio()) for number in total]


def evaluate(group, before, proof, fields):
    assert before["keys"] == proof["keys"] == [tile["key"] for tile in group]
    output = []
    for period, item in zip(before["settings"], proof["settings"], strict=True):
        assert period["limits"] == item["limits"] and period["rate"] == item["rate"]
        if item.get("open"):
            output.append(dict(limits=item["limits"], rate=item["rate"], open=True))
            continue
        tight = primary_edges(item)
        nodes = item["nodes"]
        graphs = [
            [[(target, work(group[nodes[origin][0]]["plans"][mode])[metric], mode)
              for target, mode in row] for origin, row in enumerate(tight)]
            for metric in range(len(fields))
        ]
        certificates = [certify(graph) for graph in graphs]
        options = {}
        for name, cert, graph in zip(fields, certificates, graphs, strict=True):
            options[name] = dict(**cert, vector=cycle_vector(cert, graph, nodes, group))
        output.append(dict(limits=item["limits"], rate=item["rate"], options=options,
                           simultaneous=compatible_cycle(graphs, certificates)))
    return dict(keys=proof["keys"], family=proof["family"], settings=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    group, previous, proof = inputs(spec)
    result = [evaluate(tiles, before, graph, spec["resources"])
              for tiles, before, graph in zip(group, previous, proof, strict=True)]
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cohorts=result)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print("Optimized converter, issue and result counts at optimal throughput", flush=True)


if __name__ == "__main__":
    main()
