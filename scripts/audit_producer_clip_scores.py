"""Bind independent clipping decisions and output replay to frozen operands."""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from producer_clip_audit import check_operator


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
            "producer_clip_audit.py",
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
    parent_path = ROOT / source["producer_report"]
    assert digest(parent_path) == source["producer_report_sha256"]
    parent = json.loads(parent_path.read_text())
    precision_path = ROOT / parent["precision_report"]
    assert digest(precision_path) == parent["precision_report_sha256"]
    precision = json.loads(precision_path.read_text())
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
        candidate_score_pairs_checked=0,
        quality_records_checked=0,
        limitations=[
            "Independent decisions/output replay uses offline wide products; no runtime receiving product.",
            "The diagonal score is approximate; validation does not make it an error bound or final task metric.",
            "Logical cost is not hardware timing, energy, ports or full source/fanout integration.",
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
        prior = next(
            o
            for o in parent["operators"]
            if (o["capture"], o["layer"]) == (identity["capture"], identity["layer"])
        )
        baseline = next(c for c in prior["cases"] if c["key"] == "exact-producer-trim")
        first = op["cases"][0]
        assert (
            op["absmax_replayed"]
            and first["groups"] == baseline["groups"]
            and first["output_identity"] == baseline["output_identity"]
            and first["metrics"] == baseline["metrics"]
        )
        path = ROOT / op["arrays"]
        assert digest(path) == op["arrays_sha256"]
        with np.load(path, allow_pickle=False) as saved:
            integers, outputs, scores = check_operator(
                data["patches"], weight, bias, data["reference_fp64"], op, saved
            )
        report["integer_values_checked"] += integers
        report["fp32_values_checked"] += outputs
        report["candidate_score_pairs_checked"] += scores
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
