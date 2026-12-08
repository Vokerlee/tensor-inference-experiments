"""Derive a reproducible decoder scope from hash-bound frozen operator names.

No model, activation or checkpoint is loaded. Select all already studied
operators in native execution order, independent of activation quality metrics.
"""

import argparse
import gzip
import json
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        return json.load(stream)


def derive(reference, frozen):
    if reference["status"] != "complete" or frozen["status"] != "complete":
        raise ValueError("complete native and frozen evidence required")
    captured = {}
    for op in frozen["operators"]:
        captured.setdefault(op["capture"], []).append(op["layer"])
    if (
        not captured
        or any(len(names) != len(set(names)) for names in captured.values())
        or len({tuple(sorted(names)) for names in captured.values()}) != 1
    ):
        raise ValueError("unique and identical operator sets across captures required")
    wanted = set(next(iter(captured.values())))
    calls = reference["repeats"][0]["convolutions"]
    chosen = [call for call in calls if call["layer"] in wanted]
    names = [call["layer"] for call in chosen]
    if set(names) != wanted or len(names) != len(set(names)):
        raise ValueError("every selected operator must occur once in native execution")
    selected = sum(c["dense_macs"] for c in chosen)
    total = sum(c["dense_macs"] for c in calls)
    return dict(
        selected_layers=names,
        selected_dense_3x3_macs=selected,
        all_dense_3x3_macs=total,
        fraction=selected / total,
        meaning="Coverage among recorded dense3x3 convolution MACs only, not total network computation or energy",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    scope = derive(load(args.reference), load(args.frozen))
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            **provenance,
            reference_sha256=digest(args.reference),
            frozen_sha256=digest(args.frozen),
            **scope,
        ),
    )


if __name__ == "__main__":
    main()
