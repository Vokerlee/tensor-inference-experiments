"""Preserve complete native arithmetic, source cubes and layout certificates."""

import argparse
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import traceback

from native_cohort_arithmetic import primitive
from native_cohort_work import canonical_layout, cube_record, matching_extrema


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "a1c66d3ea758c275d112dc42569921681cc870afc01ed9ada9d12e90aed4abdb"
SOURCE_FILES = (
    "scripts/native_cohort_work.py", "scripts/native_cohort_arithmetic.py",
    "scripts/audit_cohort_native.py", "scripts/audit_cohort_graph.py",
    "scripts/probe_native_cohort_work.py", "scripts/audit_native_cohort_work.py",
    "tests/test_native_cohort_work.py", ".github/workflows/native-cohort-work.yml",
    "scripts/finite_window_feeder.py", "scripts/research_log_capsule.py",
)
SCOPE = dict(metric="ideal native vector issues", lhs_bytes_per_issue=256,
             arithmetic="declared FP32 nearest-even model; not arbitrary-chip conformance",
             excludes=["cycles", "energy", "RHS ports", "retirement", "source reads",
                       "classification", "conversion", "task quality", "host speed"])


def write_json(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")
    if sum(item.stat().st_size for item in path.parent.iterdir() if item.is_file()) > 8 * 1024**2:
        raise ValueError("Frozen raw evidence cap exceeded; campaign is inconclusive")


def campaign(directory, protocol):
    if protocol != PROTOCOL:
        raise ValueError("Protocol differs from the frozen preimplementation protocol")
    directory = directory.resolve()
    if directory.parent != ROOT / "results" or directory.exists():
        raise ValueError("A fresh direct child of repository results/ is required")
    directory.mkdir(parents=True)
    profiles = 0

    def cube(count, edges):
        nonlocal profiles
        profiles += 1 << count
        if profiles > 300000:
            raise ValueError("Frozen source-profile cap reached; no subsampling permitted")
        return cube_record(count, edges)

    try:
        write_json(directory / "sources.json", dict(
            protocol_sha256=protocol,
            revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            files={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCE_FILES}))
        primitives = [primitive(flags, name) for flags in product((0, 1), repeat=2)
                      for name in ("e4m3fn", "e5m2")]
        write_json(directory / "primitives.json", primitives)
        graphs = []
        for count in range(1, 6):
            possible = list(combinations(range(count), 2))
            for pattern in range(1 << len(possible)):
                edges = [[a, b, 1] for bit, (a, b) in enumerate(possible) if pattern & (1 << bit)]
                graphs.append(cube(count, edges))
            write_json(directory / "graphs.json", graphs)
        matchings = []
        for pairs in range(5):
            for isolates in range(3):
                for weights in product((1, 2, 5), repeat=pairs):
                    count = 2 * pairs + isolates
                    edges = [[2 * index, 2 * index + 1, weight]
                             for index, weight in enumerate(weights)]
                    record = cube(count, edges)
                    record.update(weights=list(weights), isolates=isolates,
                                  predicted_extrema=[matching_extrema(weights, isolates, safe)
                                                     for safe in range(count + 1)])
                    matchings.append(record)
            write_json(directory / "matchings.json", matchings)
        layouts = [canonical_layout(h, w, c)
                   for h, w in ((3, 3), (3, 4), (4, 4), (4, 5), (5, 5))
                   for c in (128, 256, 384)]
        write_json(directory / "layouts.json", layouts)
        controls = dict(k33=cube(6, [[a, b, 1] for a in range(3) for b in range(3, 6)]),
                        triangle=cube(3, [[0, 1, 1], [0, 2, 1], [1, 2, 1]]),
                        scope=SCOPE, source_profiles=profiles, status="complete")
        # Evaluate the counter only after construction of both control cubes.
        controls["source_profiles"] = profiles
        write_json(directory / "controls.json", controls)
        print(json.dumps(dict(status="complete", primitives=len(primitives), graphs=len(graphs),
                              matchings=len(matchings), layouts=len(layouts), source_profiles=profiles)))
    except Exception:
        write_json(directory / "producer-first-failure.json", dict(
            status="inconclusive", source_profiles_started=profiles, traceback=traceback.format_exc()))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    campaign(args.output, args.protocol_sha256)


if __name__ == "__main__":
    main()
