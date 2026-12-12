"""Preserve all seven frozen receivers and both declared BF16 rounders."""

import argparse
from pathlib import Path

from experiment_evidence import save_report, source_provenance
from source_observer_floor import ALPHA, C, EPSILON, STEP, codec_controls, rational, receivers, record


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["source_observer_floor.py", "probe_source_observer_floor.py", "audit_source_observer_floor.py"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    directory = parser.parse_args().output
    provenance = source_provenance(ROOT, SOURCES)
    report = {
        "status": "complete", "schema": "source-observer-floor-v1",
        "scope": "Fixed synthetic finite-source ambiguity; ideal real receiver; no neural or hardware energy claim",
        "source": provenance,
        "constants": {"amplitude": rational(C), "epsilon": rational(EPSILON),
                      "alpha": rational(ALPHA), "step": rational(STEP)},
        "receivers": [record(receiver) for receiver in receivers()],
        "codec_controls": codec_controls(),
    }
    directory.mkdir(parents=True, exist_ok=False)
    save_report(directory / "report.json", report)
    print(f"Preserved {len(report['receivers'])} receivers and {len(report['codec_controls'])} codec controls")


if __name__ == "__main__":
    main()
