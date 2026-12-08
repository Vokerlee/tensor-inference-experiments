"""Replay ordinary-product local aggregation against historical receiver words."""

import argparse
import gzip
from io import TextIOWrapper
import json
from pathlib import Path

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from audit_pre_return_roles import counts
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from isolated_weight_receiver import prepare
from pre_return_receiver import replay
from probe_isolated_axis_receiver import load
from probe_isolated_weight_receiver import SOURCES as WEIGHT_SOURCES
from probe_spatial_digit_quality import error_record

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "pre_return_receiver.py",
            "pre_return_aggregate.py",
            "pre_return_retirement.py",
            "raw_scale_aggregate.py",
            "raw_scale_retirement.py",
            "audit_pre_return_roles.py",
            *WEIGHT_SOURCES,
        )
    )
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--historical", required=True, type=Path)
    parser.add_argument("--layout", choices=("paired", "raw-scale"), default="paired")
    parser.add_argument("--axis", required=True, choices=("row", "column"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    provenance = source_provenance(ROOT, SOURCES)
    parent, previous = load(args.parent), load(args.historical)
    assert (
        parent["status"] == previous["status"] == "complete"
        and previous["axis"] == args.axis
    )
    work = ROOT / parent["work_report"]
    assert digest(work) == parent["work_report_sha256"]
    old_headers = args.historical.parent / previous["headers"]
    assert digest(old_headers) == previous["headers_sha256"]
    grids = {}
    with gzip.open(old_headers, "rt") as stream:
        for line in stream:
            record = json.loads(line)
            if record["case"] == "isolated":
                assert record["operator"] not in grids
                grids[record["operator"]] = record["groups"]
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        axis=args.axis,
        layout=args.layout,
        parent_sha256=digest(args.parent),
        historical_sha256=digest(args.historical),
        operators=[],
        limitations=[
            "Executed native CPU INT8 and numerical local aggregation, not a physical return-boundary implementation or achieved schedule/energy.",
            "Ordinary array products and weight contexts remain; six semantic planes plus O(N) row scratch exclude software product batches and do not establish SRAM ports or queues.",
            "Historical frozen inputs only; no new model, capture or output tensor archive.",
        ],
    )
    headers = args.output / "dispatch-headers.jsonl.gz"
    with (
        headers.open("xb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed,
        TextIOWrapper(compressed, encoding="utf8") as stream,
    ):
        for identity, data, weight, bias in operators(ROOT, work):
            index = len(report["operators"])
            before = previous["operators"][index]
            assert all(before[k] == v for k, v in identity.items())
            old = before["cases"]["isolated"]
            result = replay(
                data["patches"],
                prepare(weight, bias, axis=args.axis),
                mode="isolate-fixed1",
                layout=args.layout,
            )
            assert array_identity(result.output) == old["output_identity"]
            metrics, regions = error_record(result.output, data["reference_fp64"])
            assert (
                metrics == old["metrics"] and regions.tolist() == old["per_region_sse"]
            )
            assert result.work["issued_vectors"] == old["work"]["issued_vectors"]
            assert (
                result.work["scalar_scale_multiplies"]
                == old["work"]["scalar_scale_multiplies"]
            )
            predicted = 0
            assert len(result.source_statistics) == len(grids[index])
            for current, expected in zip(result.source_statistics, grids[index]):
                assert all(
                    current[k] == v for k, v in expected.items() if k != "packet_panels"
                )
                flags = np.asarray(current["code_coordinate_active"], bool).reshape(
                    4, 4, -1
                )
                for panel in current["pre_return_panels"]:
                    active = flags & np.asarray(
                        panel["weight_coordinate_active"], bool
                    ).reshape(4, 4, 1)
                    _, returned = counts(
                        active,
                        np.asarray(current["mode"]),
                        np.asarray(current["outlier"]),
                    )
                    predicted += int(returned.sum())
            assert predicted == result.work["fixed_return_vectors"]
            report["operators"].append(
                dict(
                    **identity,
                    shape=list(data["patches"].shape),
                    output_identity=array_identity(result.output),
                    metrics=metrics,
                    per_region_sse=regions.tolist(),
                    historical_words_and_grids_exact=True,
                    work=result.work,
                )
            )
            stream.write(
                json.dumps(
                    dict(operator=index, groups=result.source_statistics),
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
            save_report(args.output / "report.json", report)
            print("PRE_RETURN_OPERATOR", args.axis, index + 1, flush=True)
    assert len(report["operators"]) == len(previous["operators"]) == len(grids) == 48
    report.update(
        status="complete", headers=headers.name, headers_sha256=digest(headers)
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
