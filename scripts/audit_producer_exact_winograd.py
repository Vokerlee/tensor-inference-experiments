"""Independently replay all seven producer-grid controls on frozen operators."""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from producer_exact_audit import check_operator


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "producer_exact_audit.py",
            "one_sided_post_audit.py",
            "audit_winograd_precision_control.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
            "frozen_spatial_inputs.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete"
    precision_path = ROOT / source["precision_report"]
    assert digest(precision_path) == source["precision_report_sha256"]
    precision = json.loads(precision_path.read_text())
    work = ROOT / precision["source_report"]
    assert digest(work) == precision["source_report_sha256"]
    previous_path = ROOT / source["previous_report"]
    assert digest(previous_path) == source["previous_report_sha256"]
    previous = json.loads(previous_path.read_text())
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        operators=[],
        integer_values_checked=0,
        fp32_values_checked=0,
        quality_records_checked=0,
        limitations=[
            "Offline binary64 dots verify integer outputs; they are not target execution.",
            "FP32 transform/inverse association is replayed with Torch; no hardware energy is inferred.",
            "Pixel-grid producer statistics are patch-local; no full-network quality claim.",
        ],
    )
    save_report(output / "report.json", report)
    for identity, data, weight, bias in operators(ROOT, work):
        op = next(
            o
            for o in source["operators"]
            if (o["capture"], o["layer"]) == (identity["capture"], identity["layer"])
        )
        assert all(op[k] == v for k, v in identity.items())
        path = ROOT / op["arrays"]
        assert digest(path) == op["arrays_sha256"]
        prior = next(
            o
            for o in previous["operators"]
            if (o["capture"], o["layer"]) == (identity["capture"], identity["layer"])
        )
        assert prior["producer"] == op["producer"] and op["previous_cases_replayed"]
        current_cases = {c["key"]: c for c in op["cases"]}
        assert all(current_cases[c["key"]] == c for c in prior["cases"])
        prior_path = ROOT / prior["arrays"]
        assert digest(prior_path) == prior["arrays_sha256"]
        with np.load(path, allow_pickle=False) as saved, np.load(
            prior_path, allow_pickle=False
        ) as old:
            for key in old.files:
                np.testing.assert_array_equal(saved[key], old[key])
            integers, outputs = check_operator(
                data["patches"], weight, bias, data["reference_fp64"], op, saved
            )
        report["integer_values_checked"] += integers
        report["fp32_values_checked"] += outputs
        report["quality_records_checked"] += len(op["cases"])
        report["operators"].append(
            dict(
                capture=op["capture"], layer=op["layer"], cases_checked=len(op["cases"])
            )
        )
        save_report(output / "report.json", report)
        print(f"audited {len(report['operators'])}: {op['layer']}", flush=True)
    assert len(report["operators"]) == len(source["operators"])
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
