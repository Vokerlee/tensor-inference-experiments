"""Reinterpret every preserved selective-reference operator, without weights."""

import argparse
import json
from pathlib import Path
import platform

import numpy as np

from array_evidence_audit import digest
from bf16_observation_contract import bf16_words, counts, panel_observations
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "reports/statistics/2026-11-24-selective-reference"
SOURCES = ("bf16_observation_contract.py", "probe_observation_contract.py", "audit_observation_contract.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    index = json.loads((INPUT / "evidence.json").read_text())
    entries = [item for item in index["files"] if item["kind"] == "referenced-array"
               and item["archive"].startswith("selective-operators-")
               and item["archive"].endswith("-audit.npz")]
    if len(entries) != 24 or len({item["archive"] for item in entries}) != 24:
        raise ValueError("exactly the complete 24-case archived operator corpus is required")
    report = dict(schema=1, status="running", provenance=source_provenance(ROOT, SOURCES),
                  python=platform.python_version(), numpy=np.__version__, panel_columns=128,
                  input_index_sha256=digest(INPUT / "evidence.json"), cases=[])
    for number, item in enumerate(entries):
        relative = Path(item["archive"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("input escapes archived evidence")
        path = INPUT / relative
        if path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
            raise ValueError("archived input differs from its manifest")
        with np.load(path, allow_pickle=False) as archive:
            candidate, error = archive["candidate_fp32"], archive["error_bound"]
            reference, accepted = archive["reference_fp32"], archive["accepted"]
            repaired = archive["output_bf16"]
        arrays = panel_observations(candidate, error, reference, accepted)
        if repaired.dtype != np.uint16 or repaired.shape != reference.shape:
            raise ValueError("repaired output dtype or shape changed")
        reference_words = bf16_words(reference)
        normalized = np.where((repaired & 0x7FFF) == 0, np.uint16(0), repaired)
        if not np.array_equal(normalized, reference_words):
            raise ValueError("archived repaired output differs from reference")
        encoded = args.output / f"panels-{number:02d}.npz"
        np.savez_compressed(encoded, **arrays)
        record = dict(input=item["archive"], input_sha256=item["sha256"],
                      shape=list(reference.shape), arrays=encoded.name,
                      arrays_sha256=digest(encoded), counts=counts(arrays))
        report["cases"].append(record)
        print(json.dumps(record), flush=True)
    keys = report["cases"][0]["counts"]
    report["counts"] = {key: sum(case["counts"][key] for case in report["cases"]) for key in keys}
    report["status"] = "complete"
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
