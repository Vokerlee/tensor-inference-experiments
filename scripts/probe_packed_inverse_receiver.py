"""Execute packed CPU INT8 inverses and replay every historical output bit.

Historical same-grid spatial-retirement outputs are cryptographically bound to
the old captured inputs/weights. No extra reference product or runtime decision
GEMM is needed. Save statistics and current dispatch traces, never output arrays.
"""

import argparse
from dataclasses import replace
import gzip
import hashlib
from io import TextIOWrapper
import json
from pathlib import Path

import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from isolated_axis_receiver import MODES
from packed_inverse_receiver import prepare, replay
from probe_isolated_axis_receiver import SOURCES as ISOLATED_SOURCES, load
from probe_spatial_digit_quality import error_record

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "packed_inverse_receiver.py",
            "packed_inverse_scatter.py",
            "packed_inverse_packets.py",
            *ISOLATED_SOURCES,
        )
    )
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--historical", required=True, type=Path)
    parser.add_argument("--axis", choices=("row", "column"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    parent, historical = load(args.parent), load(args.historical)
    assert (
        parent["status"] == historical["status"] == "complete"
        and historical["axis"] == args.axis
    )
    work = ROOT / parent["work_report"]
    assert digest(work) == parent["work_report_sha256"]
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    report = dict(
        status="running",
        **provenance,
        axis=args.axis,
        modes=list(MODES),
        parent_sha256=digest(args.parent),
        historical_sha256=digest(args.historical),
        operators=[],
        limitations=[
            "Historical48 operators/two old inputs, not a complete changed network or population quality.",
            "NativeCPU INT8 products verify a proposed K256/N128 digital contract, not execution on the target or analog products.",
            "Weights are cached signed/concatenated code banks without requantization. Row compaction, extra bank payload/setup, metadata and real ports are additional costs.",
            "The fixed current-zero lookup uses a declared hypothetical byte-bank map, not the target's unknown bank organization.",
            "Output hashes replay complete regenerated tensors. Dispatch traces/statistics alone do not reconstruct those numerical tensors.",
        ],
    )
    headers = args.output / "dispatch-headers.jsonl.gz"
    with (
        headers.open("xb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed,
        TextIOWrapper(compressed, encoding="utf8") as stream,
    ):
        for identity, data, weight, bias in operators(ROOT, work):
            old = historical["operators"][len(report["operators"])]
            assert all(old[k] == v for k, v in identity.items())
            prepared = prepare(weight, bias, axis=args.axis)
            entry = dict(**identity, shape=list(data["patches"].shape), cases={})
            for mode in MODES:
                result = replay(
                    data["patches"], replace(prepared, packet_banks={}), mode=mode
                )
                before = old["cases"][mode]["layouts"]["spatial"]
                assert array_identity(result.output) == before["output_identity"]
                metrics, regions = error_record(result.output, data["reference_fp64"])
                assert (
                    metrics == before["metrics"]
                    and regions.tolist() == before["per_region_sse"]
                )
                assert (
                    result.work["original_supported_vectors"]
                    == before["work"]["issued_vectors"]
                )
                assert (
                    result.work["issued_vectors"]
                    <= result.work["original_supported_vectors"]
                )
                for actual, expected in zip(
                    result.source_statistics, old["cases"][mode]["grids"]
                ):
                    assert all(actual[k] == v for k, v in expected.items())
                payload = (
                    json.dumps(
                        dict(
                            operator=len(report["operators"]),
                            mode=mode,
                            groups=result.source_statistics,
                        ),
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                )
                stream.write(payload)
                entry["cases"][mode] = dict(
                    output_identity=array_identity(result.output),
                    metrics=metrics,
                    per_region_sse=regions.tolist(),
                    historical_words_exact=True,
                    source_header_sha256=hashlib.sha256(payload.encode()).hexdigest(),
                    work=result.work,
                )
            report["operators"].append(entry)
            save_report(args.output / "report.json", report)
            print(
                "PACKED_NATIVE_OPERATOR",
                args.axis,
                len(report["operators"]),
                flush=True,
            )
    assert len(report["operators"]) == len(historical["operators"]) == 48
    report.update(
        status="complete", headers=headers.name, headers_sha256=digest(headers)
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
