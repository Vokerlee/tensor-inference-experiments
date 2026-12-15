"""Preserve every frozen direction/source/output record for balanced FP8 inputs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys

from balanced_fp8_residuals import FORMAT, PARENT, PARENT_SHA, evaluate


ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple("scripts/" + name + ".py" for name in (
    "balanced_fp8_residuals", "probe_balanced_fp8", "audit_balanced_fp8",
    "check_balanced_fp8", "whole_receiver_data", "whole_receiver_bounds",
    "audit_whole_receiver_scope", "research_log_capsule",
)) + (".github/workflows/balanced-fp8.yml",)


def save(path, data):
    path.write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


def produce(directory, protocol):
    directory = directory.resolve()
    directory.relative_to(ROOT / "results")
    directory.mkdir(parents=True, exist_ok=False)
    report, outputs = evaluate(ROOT)
    save(directory / "report.json", report)
    save(directory / "outputs.json", outputs)
    inputs = [PARENT, *[path.relative_to(ROOT)
                        for path in sorted((ROOT / "data/whole-receiver-scope-20261215").iterdir())]]
    save(directory / "metadata.json", {
        "format": FORMAT, "protocol_sha256": protocol,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCES},
        "input_sha256": {str(path): sha256((ROOT / path).read_bytes()).hexdigest() for path in inputs},
        "parent_sha256": PARENT_SHA, "python": sys.version, "platform": platform.platform(),
        "numerical_execution": "hosted standard-library CPU",
    })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    report = produce(args.output, args.protocol_sha256)
    print(json.dumps({key: report[key] for key in (
        "status", "unequal_receiving_losses", "same_listed_statistics", "same_quantized_codes")}))


if __name__ == "__main__":
    main()
