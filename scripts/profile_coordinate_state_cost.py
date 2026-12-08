"""Isolate coordinate retention and three explicitly different codec placements.

Logical bytes at selected interfaces only: inverse/spatial/ARG/cache traffic,
physical line packing, banks and energy coefficients remain separate.
"""

import argparse
import hashlib
import json
from pathlib import Path

from array_evidence_audit import digest
from audit_bf16_control_headers import audit
from experiment_evidence import save_report, source_provenance
from statistical_jsonl import lines

ROOT = Path(__file__).resolve().parents[1]


def placement_bytes(read, write, updates, raw_return, *, narrow, initialization=0):
    if (
        any(
            type(v) is not int or v < 0
            for v in (read, write, updates, raw_return, initialization)
        )
        or type(narrow) is not bool
    ):
        raise ValueError("nonnegative byte/update counts and explicit format required")
    state = read + write + initialization
    return dict(
        retained_coordinate_logical_bytes=state,
        inline_state_codec_bytes=state,
        raw_sram_staged_bytes=state + 2 * raw_return,
        post_fp32_store_codec_bytes=state
        + 2 * raw_return
        + (8 * updates if narrow else 0),
        additional_fp32_staging_write_read_bytes=8 * updates if narrow else 0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "audit_bf16_control_headers.py",
            "statistical_jsonl.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    verified = audit(args.source)
    with lines(args.source) as stream:
        report = json.load(stream)
    cases = []
    for case in report["cases"]:
        if "coordinate_state_format" not in case:
            continue
        format = case["coordinate_state_format"]
        read = sum(c["work"]["coordinate_state_read_bytes"] for c in case["calls"])
        write = sum(c["work"]["coordinate_state_write_bytes"] for c in case["calls"])
        initialization = sum(
            c["work"]["coordinate_state_initialization_bytes"] for c in case["calls"]
        )
        updates = write // (4 if format == "fp32" else 2)
        raw = sum(c["work"]["fixed_fp32_return_bytes"] for c in case["calls"])
        cases.append(
            dict(
                case=case["case"],
                format=format,
                inverse=case["coordinate_inverse_layout"],
                quality=case["vs_native"],
                state_reads=read,
                state_writes=write,
                state_initialization_bytes=initialization,
                scalar_updates=updates,
                raw_fixed_return_bytes=raw,
                to_fp32_values=sum(
                    c["work"]["coordinate_state_to_fp32_values"] for c in case["calls"]
                ),
                from_fp32_values=sum(
                    c["work"]["coordinate_fp32_to_state_values"] for c in case["calls"]
                ),
                maximum_owned_internal_workspace_bytes=max(
                    c["work"]["peak_internal_result_workspace_bytes"]
                    for c in case["calls"]
                ),
                **placement_bytes(
                    read,
                    write,
                    updates,
                    raw,
                    narrow=format != "fp32",
                    initialization=initialization,
                ),
            )
        )
    baseline = next(c for c in cases if c["case"] == "quadratic-fp32-column")
    for case in cases:
        case["placement_ratios_to_fp32_column"] = {
            key: case[key] / baseline[key]
            for key in (
                "inline_state_codec_bytes",
                "raw_sram_staged_bytes",
                "post_fp32_store_codec_bytes",
            )
        }
    pair = [
        next(c for c in report["cases"] if c["case"] == label)
        for label in ("quadratic-fp16-library", "quadratic-fp16-column")
    ]
    hashes = {c["case"]: hashlib.sha256() for c in pair}
    with lines(args.source.parent / report["headers"]) as stream:
        for line in stream:
            record = json.loads(line)
            label = record.pop("case")
            if label in hashes:
                hashes[label].update(
                    json.dumps(
                        record, sort_keys=True, separators=(",", ":"), allow_nan=False
                    ).encode()
                )
    matched = dict(
        final_words_exact=pair[0]["output_identity"] == pair[1]["output_identity"],
        all_layer_inputs_outputs_exact=[
            (c["layer"], c["input_identity"], c["output_identity"])
            for c in pair[0]["calls"]
        ]
        == [
            (c["layer"], c["input_identity"], c["output_identity"])
            for c in pair[1]["calls"]
        ],
        complete_current_headers_exact=len({h.hexdigest() for h in hashes.values()})
        == 1,
        current_header_canonical_hashes={
            label: h.hexdigest() for label, h in hashes.items()
        },
    )
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            **provenance,
            parent_sha256=digest(args.source),
            headers_sha256=verified["headers_sha256"],
            cases=cases,
            fp16_inverse_pair=matched,
            limitations=[
                "These are distinct conditional placements: inline codecs bypass raw SRAM, raw-staged codecs write/read raw results once, and post-store codecs additionally write/read FP32 updated state before encoding.",
                "All numerical software coordinate updates, including known-zero rows, are charged. No unimplemented zero-pruned state update is credited.",
                "This is not total SRAM/NoC energy: inverse/spatial, operand/cache, metadata and source accesses, converter service, physical line packing and ports are additional. Fixed FP32 array returns do not shrink.",
                "Only peak owned coordinate/inverse arrays are compared; complete host or chip memory, physical arena aliasing and overlapped schedules are not established.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
