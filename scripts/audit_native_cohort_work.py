"""Independently audit the frozen native cohort campaign and six false claims."""

import argparse
from copy import deepcopy
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import traceback

from audit_cohort_graph import counterexample, cube, layout
from audit_cohort_native import audit_native, require


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "a1c66d3ea758c275d112dc42569921681cc870afc01ed9ada9d12e90aed4abdb"
SOURCE_FILES = (
    "scripts/native_cohort_work.py", "scripts/native_cohort_arithmetic.py",
    "scripts/audit_cohort_native.py", "scripts/audit_cohort_graph.py",
    "scripts/probe_native_cohort_work.py", "scripts/audit_native_cohort_work.py",
    "tests/test_native_cohort_work.py", ".github/workflows/native-cohort-work.yml",
    "scripts/finite_window_feeder.py", "scripts/research_log_capsule.py",
)


def scope(record):
    require(record == dict(
        metric="ideal native vector issues", lhs_bytes_per_issue=256,
        arithmetic="declared FP32 nearest-even model; not arbitrary-chip conformance",
        excludes=["cycles", "energy", "RHS ports", "retirement", "source reads",
                  "classification", "conversion", "task quality", "host speed"]),
        "Native issue counts cannot be relabeled measured time or energy")


def rejected(name, kind, value, check):
    try:
        check(value)
    except ValueError as error:
        return dict(name=name, kind=kind, input=value, reason=str(error), rejected=True)
    raise ValueError(f"False claim accepted: {name}")


def adverse_controls(primitives, layouts, controls):
    unsafe = deepcopy(primitives[0])
    unsafe.update(eligible=True, adaptive=unsafe["forced_fp8"], issues=dict(baseline=2, adaptive=1))
    capacity = deepcopy(primitives[-1])
    capacity["adaptive"]["split"] = 128
    alias = deepcopy(layouts[0])
    alias["occurrences"][0]["cells"][0] = alias["count"] - 1
    sharp = deepcopy(controls["k33"])
    sharp["extrema"][4][0] = 1
    triangle = dict(count=3, edges=controls["triangle"]["edges"], safe=2, vertices=[0, 1])
    energy = deepcopy(controls["scope"])
    energy["metric"] = "measured energy"
    return [
        rejected("unsafe FP8 claimed exact", "numerical", unsafe, audit_native),
        rejected("FP8 capacity replaced by K128", "numerical/interface", capacity, audit_native),
        rejected("foreign convolution source alias", "source", alias, layout),
        rejected("K33 matching lower bound claimed sharp", "source/extremum", sharp, cube),
        rejected("triangle bipartite-rule zero witness", "source/counterexample", triangle,
                 lambda r: counterexample(r["count"], r["edges"], r["safe"], r["vertices"])),
        rejected("native issues claimed measured energy", "scope", energy, scope),
    ]


def audit(directory, protocol):
    require(protocol == PROTOCOL, "Different preimplementation protocol")
    directory = directory.resolve()
    require(directory.parent == ROOT / "results" and directory.is_dir(), "Owned result child required")
    initial = {"sources.json", "primitives.json", "graphs.json", "matchings.json",
               "layouts.json", "controls.json"}
    require({p.name for p in directory.iterdir()} == initial, "Missing, stale or partial producer evidence")

    def read(name):
        return json.loads((directory / f"{name}.json").read_text())

    sources = read("sources")
    require(sources["protocol_sha256"] == protocol, "Wrong bound protocol")
    require(sources["revision"] == subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "Wrong source revision")
    require(sources["files"] == {name: sha256((ROOT / name).read_bytes()).hexdigest()
                                 for name in SOURCE_FILES}, "Wrong source file binding")
    primitives = read("primitives")
    expected = [(list(bits), fmt) for bits in product((0, 1), repeat=2) for fmt in ("e4m3fn", "e5m2")]
    require([(r["safe"], r["format"]) for r in primitives] == expected, "Incomplete native primitive family")
    native_checks = [audit_native(record) for record in primitives]

    graphs = read("graphs")
    profiles = index = 0
    for count in range(1, 6):
        possible = list(combinations(range(count), 2))
        for pattern in range(1 << len(possible)):
            record = graphs[index]
            edges = [[a, b, 1] for bit, (a, b) in enumerate(possible) if pattern & (1 << bit)]
            require(record["count"] == count and record["edges"] == edges and record["tails"] == 0,
                    "Missing, reordered or substituted labeled graph")
            cube(record)
            profiles += len(record["points"])
            index += 1
    require(index == len(graphs), "Unexpected extra graph records")

    matchings = read("matchings")
    index = 0
    for pairs in range(5):
        for isolates in range(3):
            for weights in product((1, 2, 5), repeat=pairs):
                record = matchings[index]
                edges = [[2 * j, 2 * j + 1, weight] for j, weight in enumerate(weights)]
                require(record["count"] == 2 * pairs + isolates and record["edges"] == edges
                        and record["tails"] == 0 and record["weights"] == list(weights)
                        and record["isolates"] == isolates, "Substituted weighted matching family")
                actual = cube(record)
                require(record["predicted_extrema"] == actual, "Sorted-weight extrema are not exact")
                profiles += len(record["points"])
                index += 1
    require(index == len(matchings), "Unexpected extra matching records")

    layouts = read("layouts")
    expected_shapes = [[h, w, c] for h, w in ((3, 3), (3, 4), (4, 4), (4, 5), (5, 5))
                       for c in (128, 256, 384)]
    require([r["shape"] for r in layouts] == expected_shapes, "Missing/reordered canonical geometry")
    layout_checks = [layout(record) for record in layouts]
    controls = read("controls")
    require(controls["status"] == "complete", "Incomplete campaign")
    k33, triangle = controls["k33"], controls["triangle"]
    require(k33["count"] == 6 and k33["tails"] == 0 and k33["edges"] ==
            [[a, b, 1] for a in range(3) for b in range(3, 6)], "Wrong K33 control")
    require(triangle["count"] == 3 and triangle["tails"] == 0 and triangle["edges"] ==
            [[0, 1, 1], [0, 2, 1], [1, 2, 1]], "Wrong triangle control")
    require(cube(k33)[4][0] == 3 and len(k33["certificate"]["matching"]) == 3,
            "Missing strict gap between matching bound one and exact amount three")
    require(cube(triangle)[2][0] == 1 and not triangle["certificate"]["bipartite"],
            "Missing nonbipartite positive-saving counterexample")
    profiles += len(k33["points"]) + len(triangle["points"])
    require(controls["source_profiles"] == profiles <= 300000, "Wrong source-profile total or cap")
    scope(controls["scope"])
    faults = adverse_controls(primitives, layouts, controls)
    result = dict(status="passed", source_profiles=profiles, primitive_checks=native_checks,
                  labeled_graphs=len(graphs), weighted_matchings=len(matchings),
                  layout_checks=layout_checks, rejected_claims=faults, scope=controls["scope"],
                  protocol_sha256=protocol, revision=sources["revision"])
    (directory / "oracle-audit.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
    require(sum(p.stat().st_size for p in directory.iterdir()) <= 8 * 1024**2, "Frozen raw evidence cap")
    print(json.dumps({key: result[key] for key in ("status", "source_profiles", "labeled_graphs",
                                                 "weighted_matchings")} | {"rejected_claims": len(faults)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    try:
        audit(args.directory, args.protocol_sha256)
    except Exception:
        directory = args.directory.resolve()
        if directory.parent == ROOT / "results" and directory.is_dir():
            (directory / "auditor-first-failure.json").write_text(json.dumps(
                dict(status="inconclusive", traceback=traceback.format_exc())) + "\n")
        raise


if __name__ == "__main__":
    main()
