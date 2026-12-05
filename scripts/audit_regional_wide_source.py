"""Regenerate every wide-source code, integer output, metric and presence count."""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from regional_wide_audit import check_case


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
            "regional_wide_audit.py",
            "winograd_integer_bounds.py",
            "spatial_affine_winograd.py",
            "frozen_spatial_inputs.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete"
    rp, pp = ROOT / source["regional_report"], ROOT / source["precision_report"]
    assert (
        digest(rp) == source["regional_report_sha256"]
        and digest(pp) == source["precision_report_sha256"]
    )
    regional, precision = json.loads(rp.read_text()), json.loads(pp.read_text())
    work = ROOT / regional["source_report"]
    assert regional["status"] == precision["status"] == "complete"
    assert precision["regional_report_sha256"] == digest(rp)
    assert (
        digest(work)
        == regional["source_report_sha256"]
        == precision["source_report_sha256"]
    )
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        operators=[],
        integer_group_values_checked=0,
        fp32_values_checked=0,
        quality_records_checked=0,
        limitations=[
            "Independent quantization/direct spatial arithmetic/presence replay; shares original input loader and separately tested symbolic range bounds",
            "No wider array execution, changed-network quality, storage codec, target cycle or energy result",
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
        reg = next(
            o
            for o in regional["operators"]
            if (o["capture"], o["layer"]) == (op["capture"], op["layer"])
        )
        post = next(
            o
            for o in precision["operators"]
            if (o["capture"], o["layer"]) == (op["capture"], op["layer"])
        )
        assert op["post_controls"] == [
            dict(key=c["key"], metrics=c["metrics"]) for c in post["cases"]
        ]
        path, parent_path = ROOT / op["arrays"], ROOT / reg["arrays"]
        assert (
            digest(path) == op["arrays_sha256"]
            and digest(parent_path) == reg["arrays_sha256"]
        )
        assert [c["activation_bits"] for c in op["cases"]] == [8, 9, 10, 11]
        with np.load(path, allow_pickle=False) as saved, np.load(
            parent_path, allow_pickle=False
        ) as parent:
            assert set(saved.files) == {
                f"a{b}-region-error-squared" for b in (8, 9, 10, 11)
            }
            for case in op["cases"]:
                integers, values = check_case(
                    data["patches"],
                    weight,
                    bias,
                    data["reference_fp64"],
                    case,
                    saved,
                    parent if case["activation_bits"] == 8 else None,
                )
                report["integer_group_values_checked"] += integers
                report["fp32_values_checked"] += values
                report["quality_records_checked"] += 1
        report["operators"].append(
            dict(capture=op["capture"], layer=op["layer"], cases_checked=4)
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
