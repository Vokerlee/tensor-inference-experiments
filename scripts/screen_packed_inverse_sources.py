"""Source-only supported packet screen on all old frozen decoder operators.

No checkpoint, weight, product or changed model is evaluated. Historical grids,
source support and all nonzero prepared-bank declarations are checked first.
Packet support counts use aligned complete coordinate blocks; costs beyond
those declarations, numerical quality and physical hardware remain unproved.
"""

import argparse
import gzip
from io import TextIOWrapper
import json
from pathlib import Path

import numpy as np
import torch

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_sources import patches
from isolated_axis_receiver import MODES, source_encoding
from packed_inverse_packets import screen
from raw_winograd_frontends import transform

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "packed_inverse_packets.py",
    "isolated_axis_receiver.py",
    "three_plus_one_scales.py",
    "inverse_axis_scale_sharing.py",
    "frozen_spatial_sources.py",
    "raw_winograd_frontends.py",
    "winograd_input_encoding.py",
    "winograd_error_observer.py",
    "winograd_precision_control.py",
    "winograd_reference.py",
    "experiment_evidence.py",
    "array_evidence_audit.py",
)


def load(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        return json.load(stream)


def add(target, counts, factor):
    for key, value in counts.items():
        target[key] = target.get(key, 0) + factor * value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--historical-row", required=True, type=Path)
    parser.add_argument("--historical-column", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    parent = load(args.parent)
    old = {"row": load(args.historical_row), "column": load(args.historical_column)}
    assert parent["status"] == "complete" and all(
        r["status"] == "complete" for r in old.values()
    )
    work = ROOT / parent["work_report"]
    assert digest(work) == parent["work_report_sha256"]
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    report = dict(
        status="running",
        **provenance,
        parent_sha256=digest(args.parent),
        historical_sha256=dict(
            row=digest(args.historical_row), column=digest(args.historical_column)
        ),
        operators=[],
        totals={},
        limitations=[
            "Exact source packet support under separately verified aligned nonzero prepared weight blocks. No checkpoint, product, changed network, hardware timing or energy is measured.",
            "Guard reuses its selected quantization grid and falls back to unpacked execution; it does not restore independent-coordinate quantization or perform an uncharged second encoding.",
            "The256x8-bit/single-read bank map is a hypothetical architectural variant. It is not evidence about the target's unknown bank organization or a scheduled producer.",
            "Full-role packet tails are reused up to a global output sign. This known common-subexpression control must be credited before counting a gain.",
            "Valid/nonzero activation lane uses do not establish nonzero MACs without per-element weight support, or switching/energy. Packed roles can duplicate operands.",
            "Prepared context counts assume materialized weight packets; address-generation alternatives, row compaction/setup, source retention/encoding and receiver routing remain additional costs.",
            "One-axis dense shape counts are an existing strong comparison, not matched source support or numerical accuracy for that different quantization grid.",
        ],
    )
    headers = args.output / "packet-groups.jsonl.gz"
    with (
        headers.open("xb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed,
        TextIOWrapper(compressed, encoding="utf8") as stream,
    ):
        for identity, data in patches(ROOT, work):
            index = len(report["operators"])
            source = transform(data, "fp32-horizontal").values
            previous = {axis: old[axis]["operators"][index] for axis in old}
            assert all(
                all(op[k] == v for k, v in identity.items()) for op in previous.values()
            )
            outputs = previous["row"]["cases"]["weight-axis"]["layouts"]["early"][
                "output_identity"
            ]["shape"][1]
            assert outputs % 128 == 0
            panels = outputs // 128
            entry = dict(
                **identity,
                shape=list(data.shape),
                output_channels=outputs,
                one_axis_dense_shape_vectors=8
                * source.shape[1]
                * ((3 * source.shape[-1] + 255) // 256)
                * panels,
                controls={},
            )
            for axis in ("row", "column"):
                for mode in MODES:
                    before = previous[axis]["cases"][mode]
                    assert (
                        before["layouts"]["early"]["work"][
                            "zero_weight_coordinate_rows"
                        ]
                        == 0
                    )
                    total = dict(
                        source_sse=0.0,
                        totals={},
                        admitted_rows=0,
                        decision_rows=0,
                        weight_contexts=0,
                        source_sign_weight_contexts=0,
                        source_sign_lane_operations=0,
                        baseline_weight_contexts=0,
                        context_row_counts=[],
                    )
                    for number, first in enumerate(range(0, source.shape[-1], 256)):
                        codes, decision, stats = source_encoding(
                            source[:, :, first : first + 256], mode, axis
                        )
                        assert (
                            dict(channel_start=first, **stats)
                            == before["grids"][number]
                        )
                        current = codes.codes.reshape(4, 4, source.shape[1], -1)
                        total["source_sse"] += stats["source_sse"]
                        for column in range(4):
                            result = screen(
                                current[:, column],
                                decision["mode"][column],
                                decision["outlier"][column],
                            )
                            for label, counts in result["totals"].items():
                                add(
                                    total["totals"].setdefault(label, {}),
                                    counts,
                                    panels,
                                )
                            total["admitted_rows"] += sum(result["admitted"])
                            total["decision_rows"] += len(result["admitted"])
                            total["weight_contexts"] += (
                                result["selected_weight_contexts"] * panels
                            )
                            total["source_sign_weight_contexts"] += (
                                result["source_sign_weight_contexts"] * panels
                            )
                            total["source_sign_lane_operations"] += (
                                result["totals"]["guarded"][
                                    "source_sign_lane_operations"
                                ]
                                * panels
                            )
                            total["baseline_weight_contexts"] += (
                                int(np.any(current[:, column] != 0, axis=(1, 2)).sum())
                                * panels
                            )
                            cohorts = {}
                            for packet in result["selected_packets"]:
                                key = tuple(tuple(x) for x in packet["weight_key"])
                                cohorts.setdefault(key, set()).update(packet["rows"])
                            total["context_row_counts"].extend(
                                sorted(len(rows) for rows in cohorts.values())
                            )
                            stream.write(
                                json.dumps(
                                    dict(
                                        operator=index,
                                        channel_start=first,
                                        axis=axis,
                                        mode=mode,
                                        column=column,
                                        **result,
                                    ),
                                    separators=(",", ":"),
                                    allow_nan=False,
                                )
                                + "\n"
                            )
                    assert (
                        total["totals"]["unpacked"]["issue_vectors"]
                        == before["layouts"]["early"]["work"]["issued_vectors"]
                    )
                    for counts in total["totals"].values():
                        counts["padded_argument_bytes"] = counts["issue_vectors"] * 256
                        counts["fixed_fp32_return_bytes"] = (
                            counts["issue_vectors"] * 512
                        )
                    entry["controls"][f"{axis}/{mode}"] = total
                    aggregate = report["totals"].setdefault(
                        f"{axis}/{mode}", dict(totals={})
                    )
                    for label, counts in total["totals"].items():
                        add(aggregate["totals"].setdefault(label, {}), counts, 1)
                    for field in (
                        "source_sse",
                        "admitted_rows",
                        "decision_rows",
                        "weight_contexts",
                        "source_sign_weight_contexts",
                        "baseline_weight_contexts",
                    ):
                        aggregate[field] = aggregate.get(field, 0) + total[field]
            report["operators"].append(entry)
            save_report(args.output / "report.json", report)
            print("PACKED_SOURCE_OPERATOR", len(report["operators"]), flush=True)
    assert (
        len(report["operators"])
        == len(old["row"]["operators"])
        == len(old["column"]["operators"])
        == 48
    )
    report.update(
        status="complete", headers=headers.name, headers_sha256=digest(headers)
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
