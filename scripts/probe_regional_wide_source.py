"""Frozen-operator pre-transform source precision screen, not an array executor."""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from probe_spatial_digit_quality import error_record
from regional_wide_source import evaluate


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regional", type=Path, required=True)
    parser.add_argument("--precision", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "regional_wide_source.py",
            "winograd_integer_bounds.py",
            "regional_int8_quantization.py",
            "probe_spatial_affine_winograd.py",
            "probe_spatial_digit_quality.py",
            "spatial_affine_winograd.py",
            "spatial_digit_execution.py",
            "frozen_spatial_inputs.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    regional = json.loads(args.regional.read_text())
    precision = json.loads(args.precision.read_text())
    assert regional["status"] == precision["status"] == "complete"
    assert precision["regional_report_sha256"] == digest(args.regional)
    work = ROOT / regional["source_report"]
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
        regional_report=str(args.regional.resolve().relative_to(ROOT)),
        regional_report_sha256=digest(args.regional),
        precision_report=str(args.precision.resolve().relative_to(ROOT)),
        precision_report_sha256=digest(args.precision),
        operators=[],
        limitations=[
            "Offline exact direct integer oracle measures frozen-operator quantization quality; no wider array executor or runtime selector is implemented",
            "Forced-F2 counts are presence-derived obligations without direct fallback, not executed matrix work or target cycles",
            "Original reused inputs and fixed W8 preparation, no per-network activation calibration; not final-network or population-quality evidence",
            "Output and code identities plus per-region statistics are retained; complete operands/results are regenerated from pinned parents instead of duplicated",
            "Wider storage packets, source/weight/result lifetimes, observer costs and target energy are not measured",
        ],
    )
    save_report(output / "report.json", report)
    for index, (identity, data, weight, bias) in enumerate(operators(ROOT, work)):
        reg = next(
            o
            for o in regional["operators"]
            if (o["capture"], o["layer"]) == (identity["capture"], identity["layer"])
        )
        post = next(
            o
            for o in precision["operators"]
            if (o["capture"], o["layer"]) == (identity["capture"], identity["layer"])
        )
        for key in ("source_arrays_sha256", "weight_fp32_sha256", "bias_fp32_sha256"):
            assert identity[key] == reg[key] == post[key]
        parent_path = ROOT / reg["arrays"]
        assert digest(parent_path) == reg["arrays_sha256"]
        cases, saved = [], {}
        with np.load(parent_path, allow_pickle=False) as parent:
            for bits in (8, 9, 10, 11):
                result, groups = evaluate(
                    data["patches"], weight, bias, bits, parent if bits == 8 else None
                )
                metrics, per_region = error_record(result, data["reference_fp64"])
                saved[f"a{bits}-region-error-squared"] = per_region
                cases.append(
                    dict(
                        activation_bits=bits,
                        weight_bits=8,
                        metrics=metrics,
                        groups=groups,
                        output_identity=array_identity(result),
                        parent_eight_bit_integer_and_retirement_identical=bits == 8,
                    )
                )
        path = output / f"operator{index:03d}.npz"
        np.savez_compressed(path, **saved)
        report["operators"].append(
            dict(
                **identity,
                cases=cases,
                post_controls=[
                    dict(key=c["key"], metrics=c["metrics"]) for c in post["cases"]
                ],
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
            )
        )
        save_report(output / "report.json", report)
        print(
            f"operator {index}: {identity['layer']}, four source precisions screened",
            flush=True,
        )
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
