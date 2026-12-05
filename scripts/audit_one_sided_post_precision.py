"""Bind independent one-sided precision replay to original decoder operands."""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from one_sided_post_audit import LIMITS, check_case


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
    regional_path = ROOT / source["regional_wide_report"]
    assert (
        digest(precision_path) == source["precision_report_sha256"]
        and digest(regional_path) == source["regional_wide_report_sha256"]
    )
    precision = json.loads(precision_path.read_text())
    regional = json.loads(regional_path.read_text())
    assert precision["status"] == regional["status"] == "complete" and regional[
        "precision_report_sha256"
    ] == digest(precision_path)
    work = ROOT / precision["source_report"]
    assert digest(work) == precision["source_report_sha256"]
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
    )
    save_report(output / "report.json", report)
    for identity, data, weight, bias in operators(ROOT, work):
        op = next(
            o
            for o in source["operators"]
            if (o["capture"], o["layer"]) == (identity["capture"], identity["layer"])
        )
        assert all(op[k] == v for k, v in identity.items())
        old = next(
            o
            for o in precision["operators"]
            if (o["capture"], o["layer"]) == (identity["capture"], identity["layer"])
        )
        reg = next(
            o
            for o in regional["operators"]
            if (o["capture"], o["layer"]) == (identity["capture"], identity["layer"])
        )
        assert op["post_controls"] == [
            dict(key=c["key"], metrics=c["metrics"]) for c in old["cases"]
        ]
        assert op["regional_controls"] == [
            dict(activation_bits=c["activation_bits"], metrics=c["metrics"])
            for c in reg["cases"]
        ]
        assert [c["key"] for c in op["cases"]] == list(LIMITS)
        path = ROOT / op["arrays"]
        assert digest(path) == op["arrays_sha256"]
        with np.load(path, allow_pickle=False) as saved:
            assert set(saved.files) == {key + "-region-error-squared" for key in LIMITS}
            for case in op["cases"]:
                checked, values = check_case(
                    data["patches"], weight, bias, data["reference_fp64"], case, saved
                )
                report["integer_values_checked"] += checked
                report["fp32_values_checked"] += values
                report["quality_records_checked"] += 1
        report["operators"].append(
            dict(capture=op["capture"], layer=op["layer"], cases_checked=3)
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
