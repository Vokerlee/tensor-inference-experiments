"""Replay current classic/quadratic F4 INT8 against old captured inputs."""

import argparse
import gzip
from io import TextIOWrapper
import json
from pathlib import Path

import torch

from array_evidence_audit import array_identity, digest
from f4_integer_receiver import prepare, replay
from quadratic_winograd import METHODS
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from probe_pre_return_receiver import SOURCES as MATCHED_SOURCES
from probe_spatial_digit_quality import error_record

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "bf16_winograd_receiver.py",
            "f4_integer_receiver.py",
            "quadratic_winograd.py",
            "winograd_error_observer.py",
            "winograd_one_axis.py",
            "winograd_mapping.py",
            "winograd_streaming.py",
            "zero_product_rows.py",
            *MATCHED_SOURCES,
        )
    )
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--historical", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads(args.parent.read_text())
    assert parent["status"] == "complete"
    historical = (
        None if args.historical is None else json.loads(args.historical.read_text())
    )
    if historical is not None:
        assert historical["status"] == "complete"
    work = ROOT / parent["work_report"]
    assert digest(work) == parent["work_report_sha256"]
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        parent_report=str(args.parent.resolve().relative_to(ROOT)),
        parent_sha256=digest(args.parent),
        historical_report_sha256=None
        if args.historical is None
        else digest(args.historical),
        historical_report=None
        if args.historical is None
        else str(args.historical.resolve().relative_to(ROOT)),
        operators=[],
        limitations=[
            "Native CPU INT8 supplies exact bounded coordinate dots for proposed K256/N128; FP32 retirement is declared numerical arithmetic, not hardware timing or energy.",
            "Common6x6->4x4 frozen operators only; current complete decoder quality is measured separately.",
            "Coordinate-sum-before-inverse state and inverse workspace are separate; no six-plane physical schedule is asserted.",
            "No new model, capture or output tensor archive.",
        ],
    )
    headers = args.output / "dispatch-headers.jsonl.gz"
    with (
        headers.open("xb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as zipped,
        TextIOWrapper(zipped, encoding="utf8") as stream,
    ):
        for identity, data, weight, bias in operators(ROOT, work):
            record = dict(**identity, shape=list(data["patches"].shape), cases={})
            index = len(report["operators"])
            for method in METHODS:
                result = replay(data["patches"], prepare(weight, bias, method=method))
                metrics, regions = error_record(result.output, data["reference_fp64"])
                case = dict(
                    output_identity=array_identity(result.output),
                    metrics=metrics,
                    per_region_sse=regions.tolist(),
                    work=result.work,
                )
                if historical is not None:
                    old = historical["operators"][index]
                    assert all(old[k] == v for k, v in identity.items())
                    before = old["cases"][method]
                    assert case["output_identity"] == before["output_identity"]
                    assert (
                        metrics == before["metrics"]
                        and regions.tolist() == before["per_region_sse"]
                    )
                    assert result.work["issued_vectors"] == before["array_vectors"]
                    assert result.work["valid_macs"] == before["valid_macs"]
                    case["historical_words_metrics_and_products_exact"] = True
                if method in ("f2", "f4"):
                    historical = data[f"{method}-bf16-output"]
                    case["vs_historical_bf16"] = error_record(
                        result.output, historical
                    )[0]
                record["cases"][method] = case
                stream.write(
                    json.dumps(
                        dict(
                            operator=index,
                            method=method,
                            groups=result.source_statistics,
                        ),
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                )
            report["operators"].append(record)
            save_report(args.output / "report.json", report)
            print("F4_INTEGER_OPERATOR", index + 1, flush=True)
    assert len(report["operators"]) == 48
    report.update(
        status="complete", headers=headers.name, headers_sha256=digest(headers)
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
