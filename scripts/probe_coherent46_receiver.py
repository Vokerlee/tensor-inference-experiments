"""Replay all four coherent source/weight guard combinations on old captures."""

import argparse
import gzip
from io import TextIOWrapper
import json
from pathlib import Path

import torch

from array_evidence_audit import array_identity, digest
from coherent46_receiver import prepare, replay
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from probe_pre_return_receiver import SOURCES as MATCHED_SOURCES
from probe_spatial_digit_quality import error_record

ROOT = Path(__file__).resolve().parents[1]
CONFIGURATIONS = {
    "source-fixed-half-weight-fixed-half": ("fixed-half", "fixed-half"),
    "source-sum-aware-weight-fixed-half": ("sum-aware", "fixed-half"),
    "source-fixed-half-weight-sum-aware": ("fixed-half", "sum-aware"),
    "source-sum-aware-weight-sum-aware": ("sum-aware", "sum-aware"),
}
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "coordinate_state.py",
            "packed_complex_inverse.py",
            "ordered_column_inverse.py",
            "bf16_winograd_receiver.py",
            "coherent46_receiver.py",
            "coherent_row_reconstruction.py",
            "coherent_pair_quantization.py",
            "complex_winograd.py",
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
    parser.add_argument(
        "--packed-states",
        action="store_true",
        help="Also replay fixed FP32/FP16/BF16 packed state controls.",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--ordered-columns",
        action="store_true",
        help="Compare global and bounded-column packed states word for word.",
    )
    parser.add_argument(
        "--rowwise-columns",
        action="store_true",
        help="Compare global and single-row inverse states word for word.",
    )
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
            "Full-complex and optional known36-real packed state are numerical controls with declared arrays, not physical SRAM. Three raw Karatsuba products pay three fixed FP32 returns without pre-return fusion.",
            "No new model, capture or output tensor archive.",
        ],
    )
    configurations = [
        (label, sg, wg, "fp32", "legacy") for label, (sg, wg) in CONFIGURATIONS.items()
    ]
    if args.packed_states or args.ordered_columns or args.rowwise_columns:
        configurations.extend(
            ("packed-" + fmt, "sum-aware", "sum-aware", fmt, "packed-column")
            for fmt in ("fp32", "fp16", "bf16")
        )
    if args.ordered_columns:
        configurations.extend(
            ("ordered-" + fmt, "sum-aware", "sum-aware", fmt, "ordered-column")
            for fmt in ("fp32", "fp16", "bf16")
        )
    if args.rowwise_columns:
        configurations.extend(
            ("rowwise-" + fmt, "sum-aware", "sum-aware", fmt, "ordered-column-rows")
            for fmt in ("fp32", "fp16", "bf16")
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
            for (
                method,
                source_guard,
                weight_guard,
                state_format,
                inverse_layout,
            ) in configurations:
                result = replay(
                    data["patches"],
                    prepare(weight, bias, weight_guard=weight_guard),
                    source_guard=source_guard,
                    state_format=state_format,
                    inverse_layout=inverse_layout,
                )
                metrics, regions = error_record(result.output, data["reference_fp64"])
                case = dict(
                    output_identity=array_identity(result.output),
                    maximum_inverse_imaginary_residual=result.work[
                        "peak_inverse_imaginary_residual"
                    ],
                    metrics=metrics,
                    per_region_sse=regions.tolist(),
                    work=result.work,
                )
                if inverse_layout in (
                    "packed-column",
                    "ordered-column",
                    "ordered-column-rows",
                ):
                    case["coordinate_state_format"] = state_format
                    case["coordinate_inverse_layout"] = inverse_layout
                if inverse_layout.startswith("ordered-column"):
                    before = record["cases"]["packed-" + state_format]
                    assert case["output_identity"] == before["output_identity"]
                    assert case["metrics"] == before["metrics"]
                    assert case["per_region_sse"] == before["per_region_sse"]
                    case["global_packed_words_metrics_exact"] = True
                    case["consumer_execution_order"] = "panel,column,K,orbit,piece,row"
                    case["consumer_column_order"] = [0, 1, 2, 3, 5]
                if historical is not None and method in CONFIGURATIONS:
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
                    assert (
                        case["maximum_inverse_imaginary_residual"]
                        == before["maximum_inverse_imaginary_residual"]
                    )
                    case["historical_words_metrics_and_products_exact"] = True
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
            print("COHERENT46_OPERATOR", index + 1, flush=True)
    assert len(report["operators"]) == 48
    report.update(
        status="complete", headers=headers.name, headers_sha256=digest(headers)
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
