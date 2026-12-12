"""Frozen six-panel copy-capacity gate on one previously selected operator."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from bounded_remote_parameters import cached_tensor, download_cases
from copy_frame_floor import copy_frontier, subset_geometry
from experiment_evidence import save_report, source_provenance
from full_operator_geometry import reconstruct_w8


ROOT = Path(__file__).resolve().parents[1]
SELECTION = Path(__file__).with_name("full_operator_cases.json")
SOURCES = (Path(__file__).name, "copy_frame_floor.py", "audit_copy_frame_floor.py",
           "bounded_remote_parameters.py", "full_operator_geometry.py",
           "full_operator_cases.json", "experiment_evidence.py", "array_evidence_audit.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    case = json.loads(SELECTION.read_text())["cases"][0]
    assert case["index"] == 0 and case["weight"]["shape"] == [768, 192]
    selection = dict(cases=[case], maximum_payload_bytes=1024**2)
    receipt = download_cases(selection, args.transient_cache)
    weight = cached_tensor(args.transient_cache, case, receipt["cases"][0], "weight")
    reconstructed, exponents = reconstruct_w8(weight)
    report = dict(status="running", scope=__doc__, **provenance,
                  selection_sha256=sha256(SELECTION.read_bytes()).hexdigest(),
                  case=case, inputs=receipt, variants={}, activations_or_inference=False,
                  fixed_grid_required=True, numerical_not_certified=True,
                  native_arithmetic_or_energy_validated=False)
    save_report(args.output / "report.json", report)
    for name, selected in (("checkpoint", weight), ("pot_w8", reconstructed)):
        geometry = subset_geometry(selected)
        frontier = copy_frontier(geometry)
        report["variants"][name] = dict(geometry=geometry, frontier=frontier,
                                         pot_exponents=exponents if name == "pot_w8" else None)
        save_report(args.output / "report.json", report)
        print(json.dumps(dict(variant=name, **{key: value for key, value in frontier.items()
                                               if key != "partitions"})), flush=True)
    report["status"] = "complete"
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
