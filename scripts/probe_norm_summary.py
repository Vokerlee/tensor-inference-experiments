"""Preserve every case of the fixed norm-summary loss and synthesis protocol."""

import argparse
import json
from pathlib import Path
import platform

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from norm_summary_bounds import Prepared, collision, evaluate, ordered_trace, ternary_vector, violations


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("norm_summary_bounds.py", "probe_norm_summary.py", "audit_norm_summary.py")
GRID_FIELDS = ("K", "x_code", "w1_code", "w2_code", "source_norms", "receiver_norms",
               "global_norms", "per_output_squared", "T_squared", "R_squared",
               "grouped_squared", "actual_squared", "groups")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    directory = parser.parse_args().output
    directory.resolve().relative_to(ROOT / "results")
    directory.mkdir(parents=True, exist_ok=False)
    report = dict(schema=1, status="running", provenance=source_provenance(ROOT, SOURCES),
                  python=platform.python_version(), grid_fields=GRID_FIELDS, grid_counts={},
                  failures=[], collisions=[], redundant_bank=None)
    path = directory / "grid.ndjson"
    with path.open("w") as stream:
        for dimension in (2, 3):
            vectors = [ternary_vector(dimension, code) for code in range(3**dimension)]
            count = 0
            for first, a in enumerate(vectors):
                for second, b in enumerate(vectors):
                    prepared = Prepared.of([a, b])
                    for source_code, source in enumerate(vectors):
                        result = evaluate(source, prepared)
                        errors = violations(dimension, result)
                        if errors:
                            report["failures"].append([dimension, source_code, first, second, errors])
                        row = [dimension, source_code, first, second] + [result[key] for key in GRID_FIELDS[4:]]
                        stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                        count += 1
            report["grid_counts"][str(dimension)] = count
            print(json.dumps(dict(dimension=dimension, cases=count)), flush=True)
    report["grid"] = dict(path=path.name, bytes=path.stat().st_size, sha256=digest(path))
    for u in (1, 2, 4, 8):
        pair = []
        for expanded in (False, True):
            source, columns = collision(u, expanded=expanded)
            result = evaluate(source, Prepared.of(columns))
            report["failures"].extend([["collision", u, expanded, error] for error in violations(u**3, result)])
            pair.append(dict(u=u, expanded=expanded, source=source, columns=columns, **result))
        if pair[0]["global_norms"] != pair[1]["global_norms"]:
            report["failures"].append(["collision", u, "descriptor"])
        if u == 4:
            for case in pair:
                case["rn32_trace"] = ordered_trace(case["source"], case["columns"])
        report["collisions"].extend(pair)
    source = [int(index < 4) for index in range(64)]
    columns = [[int(index == column % 64) for index in range(64)] for column in range(128)]
    result = evaluate(source, Prepared.of(columns))
    report["redundant_bank"] = dict(K=64, p=128, source=source, columns=columns, **result)
    report["failures"].extend([["bank", error] for error in violations(64, result)])
    report["status"] = "invalid" if report["failures"] else "complete"
    save_report(directory / "report.json", report)
    print(json.dumps(dict(status=report["status"], grid=report["grid_counts"],
                          collisions=len(report["collisions"]), failures=report["failures"])), flush=True)
    if report["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
