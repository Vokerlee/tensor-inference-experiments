"""Check row-code/scale and output-word identity at larger frozen cohorts.

Repeated captured patches exercise row geometry, not independent samples or
new task quality. Preserve JSON identities only, never tensor output files.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
import coherent46_receiver as complex_receiver
import f4_integer_receiver as real_receiver
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from probe_coherent46_receiver import SOURCES as RECEIVER_SOURCES

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "source_row_identity.py",
            "coordinate_column_inverse.py",
            *RECEIVER_SOURCES,
        )
    )
)


def row_hashes(statistics):
    first = statistics[0]
    count = len(
        first["orbits"][0]["row_identities"]
        if "orbits" in first
        else first["row_identities"]
    )
    hashes = [hashlib.sha256() for _ in range(count)]
    for group in statistics:
        records = (
            [
                (orbit["coordinate"], orbit["row_identities"])
                for orbit in group["orbits"]
            ]
            if "orbits" in group
            else [(None, group["row_identities"])]
        )
        for coordinate, rows in records:
            if len(rows) != count:
                raise ValueError("complete code/scale row identities required")
            for state, identity in zip(hashes, rows, strict=True):
                state.update(
                    json.dumps(
                        (group["channel_start"], coordinate, identity),
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode()
                )
    return [state.hexdigest() for state in hashes]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--ordered-columns", action="store_true")
    parser.add_argument("--rowwise-columns", action="store_true")
    parser.add_argument("--rows", type=int, default=53)
    parser.add_argument("--cohorts", nargs="+", type=int, default=[7, 16, 50])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if (
        not 1 <= args.rows <= 128
        or len(set(args.cohorts)) != len(args.cohorts)
        or any(not 1 <= value <= args.rows for value in args.cohorts)
    ):
        parser.error("bounded rows and unique positive cohort sizes required")
    torch.set_num_threads(2)
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads(args.parent.read_text())
    assert parent["status"] == "complete"
    work = ROOT / parent["work_report"]
    assert digest(work) == parent["work_report_sha256"]
    first_capture = min(record["capture"] for record in parent["operators"])
    candidates = [
        record for record in parent["operators"] if record["capture"] == first_capture
    ]
    selected = {
        min(candidates, key=lambda record: record["weight_shape"][1])["layer"],
        max(candidates, key=lambda record: record["weight_shape"][1])["layer"],
        "up_blocks.0.0.conv",
    }
    assert selected <= {record["layer"] for record in candidates}
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        parent_sha256=digest(args.parent),
        settings=dict(
            selected_layers=sorted(selected),
            row_count=args.rows,
            cohort_sizes=args.cohorts,
        ),
        operators=[],
        limitations=[
            "Three selected layer shapes across two old captures; patches are repeated to exercise cohort geometry. This is a fixed-operator code/output test, not independent media, a complete network at new cohorts or population quality.",
            "Optional SHA row identities are offline proof instrumentation, not hardware statistics or costs credited to a runtime selector.",
            "Native CPU INT8 supplies bounded dots. Software time and allocations do not establish chip timing, physical SRAM admission or energy.",
        ],
    )
    for identity, data, weight, bias in operators(ROOT, work):
        if identity["layer"] not in selected:
            continue
        original = data["patches"]
        indices = np.arange(args.rows) % len(original)
        patches = original[indices].copy()
        record = dict(
            **identity,
            original_rows=len(original),
            repeated_input_identity=array_identity(patches),
            cases={},
        )
        configurations = [
            ("packed-fp16", complex_receiver, "packed-column"),
            ("quadratic-fp16", real_receiver, "column"),
        ]
        if args.ordered_columns:
            configurations.append(("ordered-fp16", complex_receiver, "ordered-column"))
        if args.rowwise_columns:
            configurations.append(
                ("rowwise-fp16", complex_receiver, "ordered-column-rows")
            )
        for label, receiver, inverse_layout in configurations:
            kwargs = dict(
                state_format="fp16",
                inverse_layout=inverse_layout,
                record_source_rows=True,
            )
            if receiver is complex_receiver:
                prepared = receiver.prepare(weight, bias, weight_guard="sum-aware")
                kwargs["source_guard"] = "sum-aware"
            else:
                prepared = receiver.prepare(weight, bias)
            baseline = receiver.replay(patches, prepared, **kwargs)
            expected = row_hashes(baseline.source_statistics)
            item = dict(
                output_identity=array_identity(baseline.output),
                canonical_row_code_scale_hash=hashlib.sha256(
                    json.dumps(expected).encode()
                ).hexdigest(),
                unsplit_work=baseline.work,
                cohorts=[],
            )
            for size in args.cohorts:
                output, identities, work_totals = [], [], {}
                for first in range(0, len(patches), size):
                    result = receiver.replay(
                        patches[first : first + size], prepared, **kwargs
                    )
                    output.append(result.output)
                    identities.extend(row_hashes(result.source_statistics))
                    for field in (
                        "issued_vectors",
                        "fixed_return_vectors",
                        "valid_macs",
                        "programmed_weight_payload_bytes",
                    ):
                        work_totals[field] = (
                            work_totals.get(field, 0) + result.work[field]
                        )
                words = np.concatenate(output)
                if (
                    identities != expected
                    or array_identity(words) != item["output_identity"]
                ):
                    raise ValueError(
                        "retile changed current codes/scales or complete output words"
                    )
                for field in ("issued_vectors", "fixed_return_vectors", "valid_macs"):
                    if work_totals[field] != baseline.work[field]:
                        raise ValueError("retile changed row products or fixed returns")
                item["cohorts"].append(
                    dict(
                        size=size,
                        codes_scales_exact=True,
                        complete_output_words_exact=True,
                        work=work_totals,
                    )
                )
                del output, words, identities, result
            record["cases"][label] = item
            del prepared, baseline
        report["operators"].append(record)
        save_report(args.output / "report.json", report)
        print(
            "TYPED_RETILE_OPERATOR", identity["capture"], identity["layer"], flush=True
        )
    assert len(report["operators"]) == 6
    report["status"] = "complete"
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
