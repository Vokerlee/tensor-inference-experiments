"""Frozen common-output BF16 controls against old captures and INT8 references."""

import argparse
import gzip
from io import TextIOWrapper
import json
from pathlib import Path

import torch

from array_evidence_audit import array_identity, digest
from bf16_winograd_receiver import METHODS, prepare, replay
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
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads(args.parent.read_text())
    assert parent["status"] == "complete"
    work = ROOT / parent["work_report"]
    assert digest(work) == parent["work_report_sha256"]
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        parent_report=str(args.parent.resolve().relative_to(ROOT)),
        parent_sha256=digest(args.parent),
        operators=[],
        limitations=[
            "BF16-exact operands with CPUFP32 products, fixed modeled K128/N128; host arithmetic is not target bit fidelity or target timing/energy.",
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
            print("BF16_CONTROL_OPERATOR", index + 1, flush=True)
    assert len(report["operators"]) == 48
    report.update(
        status="complete", headers=headers.name, headers_sha256=digest(headers)
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
