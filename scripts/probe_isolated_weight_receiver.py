"""Compare actual coarse and finer weight receivers on frozen operators.

Each declared policy is a separate offline experiment. Products never select
the deployed source policy. Preserve full statistics and current dispatch
headers, with no neural output arrays or new model captures.
"""

import argparse
import gzip
from io import TextIOWrapper
import json
from pathlib import Path

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from isolated_weight_receiver import prepare, replay
from packed_inverse_receiver import prepare as coarse_prepare, replay as coarse_replay
from probe_isolated_axis_receiver import load
from probe_packed_inverse_receiver import SOURCES as PACKED_SOURCES
from probe_spatial_digit_quality import error_record

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys((Path(__file__).name, "isolated_weight_receiver.py", *PACKED_SOURCES))
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--historical", required=True, type=Path)
    parser.add_argument("--axis", required=True, choices=("row", "column"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    provenance = source_provenance(ROOT, SOURCES)
    parent, historical = load(args.parent), load(args.historical)
    assert parent["status"] == historical["status"] == "complete"
    assert historical["axis"] == args.axis
    work = ROOT / parent["work_report"]
    assert digest(work) == parent["work_report_sha256"]
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        axis=args.axis,
        parent_sha256=digest(args.parent),
        historical_sha256=digest(args.historical),
        operators=[],
        limitations=[
            "Frozen operators from two old inputs, not propagated full-network quality or hardware energy.",
            "Standard finer prepared-weight granularity is an accuracy control; its extra scale storage/reads are not assumed free.",
            "CPU INT8 products verify a proposed digital arithmetic contract, not target ISA execution, analog exactness or CPU time as chip time.",
            "Each configured policy receives one current source grid; comparison products are offline experiments, never runtime selectors.",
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
            before = old["cases"]["isolate-fixed1"]
            entry = dict(
                **identity,
                shape=list(data["patches"].shape),
                cases={},
                logical_weight_scale_values=dict(
                    coarse=4 * len(weight) * ((weight.shape[1] + 255) // 256),
                    isolated=8 * len(weight) * ((weight.shape[1] + 255) // 256),
                ),
            )
            coarse = coarse_replay(
                data["patches"],
                coarse_prepare(weight, bias, axis=args.axis),
                mode="isolate-fixed1",
            )
            assert (
                array_identity(coarse.output)
                == before["layouts"]["spatial"]["output_identity"]
            )
            prepared = prepare(weight, bias, axis=args.axis)
            expected = replay(
                data["patches"], prepared, mode="isolate-fixed1", allow_packing=False
            )
            packed = replay(data["patches"], prepared, mode="isolate-fixed1")
            assert np.array_equal(
                expected.output.view(np.uint32), packed.output.view(np.uint32)
            )
            assert (
                packed.work["original_supported_vectors"]
                == expected.work["issued_vectors"]
            )
            for label, result in (
                ("coarse", coarse),
                ("isolated", expected),
                ("packed", packed),
            ):
                assert len(result.source_statistics) == len(before["grids"])
                for actual, previous in zip(result.source_statistics, before["grids"]):
                    assert all(actual[k] == v for k, v in previous.items())
                metrics, regions = error_record(result.output, data["reference_fp64"])
                if label == "coarse":
                    assert metrics == before["layouts"]["spatial"]["metrics"]
                    assert (
                        regions.tolist()
                        == before["layouts"]["spatial"]["per_region_sse"]
                    )
                entry["cases"][label] = dict(
                    output_identity=array_identity(result.output),
                    metrics=metrics,
                    per_region_sse=regions.tolist(),
                    work=result.work,
                )
                stream.write(
                    json.dumps(
                        dict(
                            operator=len(report["operators"]),
                            case=label,
                            groups=result.source_statistics,
                        ),
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                )
            entry["packed_words_exact"] = entry["current_source_grids_exact"] = True
            report["operators"].append(entry)
            save_report(args.output / "report.json", report)
            print("WEIGHT_RECEIVER", args.axis, len(report["operators"]), flush=True)
    assert len(report["operators"]) == len(historical["operators"]) == 48
    report.update(
        status="complete", headers=headers.name, headers_sha256=digest(headers)
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
