"""Verify graph closure, reachable certificates and exact service cycle means."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
import zipfile

from audit_conv_cohort_service import frozen_root, graph, rebuild_cohorts


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-controlled-cohort-cycles-20261216/protocol.json"


def pinned(spec, name):
    path = ROOT / spec[name]
    assert sha256(path.read_bytes()).hexdigest() == spec[name + "_sha256"]
    return path


def sources(spec):
    verified = json.loads(pinned(spec, "periodic_optimum_protocol").read_text())
    periodic = json.loads(pinned(verified, "periodic_protocol").read_text())
    cohort = json.loads(pinned(periodic, "cohort_protocol").read_text())
    with zipfile.ZipFile(pinned(spec, "periodic_optimum_evidence")) as archive:
        baseline = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    assert baseline["protocol_sha256"] == spec["periodic_optimum_protocol_sha256"]
    return rebuild_cohorts(frozen_root(cohort), cohort["cohort_size"]), baseline["cohorts"], cohort["choices"]


def normalized(boundary, limits, rate):
    bank, prepared, launch, ready, matrix, link, receiver, entrants, results = boundary
    values = (prepared, launch + rate[1], matrix, link, receiver)
    offset = [max(value - bank, 0) for value in values]
    conversions = [0] * (rate[2] - len(ready)) + [max(0, value - bank) for value in ready]
    releases = [0] * (limits[0] - len(entrants)) + [max(0, value - bank) for value in entrants]
    reservations = [[end - bank, capacity] for end, capacity in results if end > bank]
    return [offset[0], offset[1], conversions, offset[2], offset[3], offset[4], releases, reservations]


def validate_cycle(item):
    cycles = item["cycle"]
    edges, potentials = item["edges"], item["potential"]
    n, d = item["mean"]
    assert Fraction(n, d).as_integer_ratio() == (n, d) and d > 0
    assert len(potentials) == len(edges) and cycles
    for i, outgoing in enumerate(edges):
        for target, ticks, _ in outgoing:
            assert potentials[target] <= potentials[i] + ticks * d - n
    total = 0
    for (node, label), (successor, _) in zip(cycles, cycles[1:] + cycles[:1], strict=True):
        target, ticks, _ = edges[node][label]
        assert target == successor
        total += ticks
    assert total * d == n * len(cycles)
    return Fraction(n, d)


def verify_setting(item, group, modes, cap):
    limits, rate = item["limits"], item["rate"]
    nodes, edges, parents = item["nodes"], item["edges"], item["parents"]
    assert len(nodes) == len(edges) == len(parents) <= cap
    origin = [0, [0, 0, [0] * rate[2], 0, 0, 0, [0] * limits[0], []]]
    assert nodes[0] == origin and parents[0] == -1
    assert len({json.dumps(node, separators=(",", ":")) for node in nodes}) == len(nodes)
    for index, (phase, state) in enumerate(nodes):
        tile = group[phase]
        history = parents[index]
        if index:
            assert 0 <= history < index and any(destination == index for destination, _, _ in edges[history])
        assert [mode for _, _, mode in edges[index]] == modes
        for successor, elapsed, mode in edges[index]:
            assert 0 <= successor < len(nodes)
            _, snapshots = graph([(mode, tile["plans"][mode])], limits, rate, capture={1}, initial=state)
            endpoint = snapshots[1]
            assert elapsed == endpoint[0]
            assert nodes[successor] == [(phase + 1) % len(group), normalized(endpoint, limits, rate)]
    return validate_cycle(item)


def compare(report, groups, old, modes, spec):
    counts, witness = Counter(), None
    for new, tiles, past in zip(report["cohorts"], groups, old, strict=True):
        assert new["keys"] == past["keys"] == [tile["key"] for tile in tiles]
        assert new["family"] == past["family"] == tiles[0]["family"]
        for item, before in zip(new["settings"], past["settings"], strict=True):
            assert item["limits"] == before["limits"] and item["rate"] == before["rate"]
            counts["settings"] += 1
            if item.get("open"):
                counts["stopped_at_state_limit"] += 1
                continue
            optimum = verify_setting(item, tiles, modes, spec["state_limit"])
            best = before["optimum"]
            prior = Fraction(best["drift"], (best["end"] - best["start"]) * len(tiles))
            assert optimum <= prior and len(item["cycle"]) % len(tiles) == 0
            counts["closed_settings"] += 1
            counts["states"] += len(item["nodes"])
            counts["edges"] += sum(len(row) for row in item["edges"])
            counts["largest_graph"] = max(counts["largest_graph"], len(item["nodes"]))
            counts["longer_cycles"] += len(item["cycle"]) > len(tiles)
            counts["improved"] += optimum < prior
            difference = prior - optimum
            if difference and (witness is None or difference > Fraction(witness["per_tile_gain"])):
                labels = [item["edges"][source][edge][2] for source, edge in item["cycle"]]
                phases = [item["nodes"][source][0] for source, _ in item["cycle"]]
                witness = dict(keys=new["keys"], family=new["family"], limits=item["limits"],
                               rate=item["rate"], per_tile_gain=str(difference),
                               before=str(prior), optimum=str(optimum), modes=labels, phases=phases,
                               previous=best["modes"])
    return dict(counts=dict(counts), witness=witness)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    results = compare(report, *sources(spec), spec)
    (args.directory / "audit.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(json.dumps(results, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
