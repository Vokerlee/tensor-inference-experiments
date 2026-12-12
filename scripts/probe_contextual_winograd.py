"""Preserve every case in the parameterless continuation witness protocol."""

import argparse
from pathlib import Path

from contextual_winograd import K_VALUES, LAST_VALUES, case
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    "contextual_winograd.py", "probe_contextual_winograd.py",
    "audit_contextual_winograd.py", "bf16_query_window.py",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    directory = parser.parse_args().output
    provenance = source_provenance(ROOT, SOURCES)
    rows = [case(k, last, sign) for k in K_VALUES for last in LAST_VALUES for sign in (-1, 1)]
    report = {
        "status": "complete", "schema": "contextual-winograd-v1",
        "scope": "Constructed full input-transform/code compatibility; no neural or hardware measurement",
        "source": provenance, "rows": rows,
    }
    directory.mkdir(parents=True, exist_ok=False)
    save_report(directory / "report.json", report)
    print(f"Preserved {len(rows)} complete cases in {directory}")


if __name__ == "__main__":
    main()
