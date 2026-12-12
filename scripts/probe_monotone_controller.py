"""Retain the complete prespecified controller and negative-feedback cases."""

import argparse
from pathlib import Path

from experiment_evidence import save_report, source_provenance
from monotone_controller import families, family_record, negative_record


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["monotone_controller.py", "probe_monotone_controller.py", "audit_monotone_controller.py"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    directory = parser.parse_args().output
    provenance = source_provenance(ROOT, SOURCES)
    report = {"status": "complete", "schema": "monotone-controller-v1",
              "scope": "Fixed scalar controller references; no neural, hardware energy or timing measurement",
              "source": provenance,
              "families": [family_record(name, controllers) for name, controllers in families()],
              "negative_control": [negative_record(length, index) for length in (1, 2, 4, 8)
                                   for index in range(2**length)]}
    directory.mkdir(parents=True, exist_ok=False)
    save_report(directory / "report.json", report)
    print(f"Preserved {len(report['families'])} families and {len(report['negative_control'])} negative-feedback trajectories")


if __name__ == "__main__":
    main()
