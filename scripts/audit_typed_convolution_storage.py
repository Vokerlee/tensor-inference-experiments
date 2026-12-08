"""Independent typed memory arithmetic and cache/PE-event replay.

Does not import the typed footprint or planner. Existing audited header
normalization and the independently checked cache primitive are reused.
No numerical receiver or learned matrix product is executed.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from operand_replacement import audit_slots, replacement_trace
from statistical_jsonl import lines

ROOT = Path(__file__).resolve().parents[1]


def rounded(value):
    return (value + 63) // 64 * 64


def inventory(
    layout,
    channels,
    outputs,
    regions,
    slots,
    contract,
    service,
    *,
    ordered_columns=False,
    rowwise_columns=False,
):
    if rowwise_columns and not ordered_columns:
        raise ValueError("row-wise inverse requires ordered column state")
    geometry, format = layout["input_geometry"], layout["format"]
    if (
        geometry not in ("complex46", "quadratic49", "f2-local")
        or format not in ("fp32", "fp16", "bf16")
        or (geometry == "f2-local" and format != "fp32")
    ):
        raise ValueError(
            "supported input geometry and implemented state format required"
        )
    source, scales = {
        "complex46": (46, 26),
        "quadratic49": (49, 49),
        "f2-local": (64, 64),
    }[geometry]
    n, groups = min(outputs, 128), (channels + 255) // 256
    k = groups * 256 if contract["padded_source"] else channels
    argument = dict(
        source_code_bytes=rounded(source * regions * k),
        source_scale_bytes=rounded(scales * regions * groups * 4),
        source_support_bytes=rounded(source * regions * groups),
        source_row_directory_bytes=rounded(8 * regions),
        weight_cache_bytes=slots * 33344,
        encoder_workspace_bytes=contract["encoder_workspace_bytes"],
    )
    if geometry == "f2-local":
        result = dict(
            main_state_bytes=96 * regions * n,
            inverse_intermediate_bytes=0,
            output_copy_bytes=64 * regions * n,
            raw_prefix_bytes=0,
            metadata_bytes=rounded(352 * regions + 64 * n),
            row_scratch_bytes=rounded(20 * n),
            receiver_workspace_bytes=contract["receiver_workspace_bytes"],
            fixed_return_queue_bytes=contract["queue_vectors"] * 512,
        )
    else:
        planes, inverse, raw = (36, 160, 2) if geometry == "complex46" else (49, 176, 1)
        if ordered_columns:
            if geometry != "complex46":
                raise ValueError("ordered columns require complex46 inputs")
            planes, inverse = 12, 96
        word = 4 if format == "fp32" else 2
        result = dict(
            coordinate_owned_bytes=(planes * word + 4 + 4 * (format == "bf16"))
            * regions
            * n,
            inverse_workspace_bytes=(64 * regions + 32) * n
            if rowwise_columns
            else inverse * regions * n,
            output_copy_bytes=64 * regions * n,
            raw_prefix_bytes=raw * regions * 512,
            state_version_reservation_bytes=rounded(
                (36 if ordered_columns else planes)
                * regions
                * service["version_tag_bytes_per_vector"]
            ),
            prefix_tag_reservation_bytes=rounded(
                raw * regions * service["prefix_tag_bytes_per_vector"]
            ),
            metadata_bytes=rounded(64 * regions),
            receiver_workspace_bytes=contract["receiver_workspace_bytes"],
            fixed_return_queue_bytes=contract["queue_vectors"] * 512,
        )
    result["inflight_state_register_reservation_bytes"] = (
        contract["queue_vectors"] * service["inflight_state_bytes_per_packet"]
    )
    result["queue_descriptor_reservation_bytes"] = rounded(
        contract["queue_vectors"] * service["descriptor_bytes_per_packet"]
    )
    return dict(
        argument=argument,
        result=result,
        weight_slot_bytes=33344,
        argument_peak_bytes=sum(argument.values()),
        result_peak_bytes=sum(result.values()),
    )


def event_replay(contexts, cohort, slots, policy, *, ordered_columns=False):
    conjugate = (0, 1, 2, 4, 3, 5)
    columns = tuple(
        3 if j in (3, 4) else j
        for i in range(6)
        for j in range(6)
        if (i, j) <= (conjugate[i], conjugate[j])
        for _ in range(1 if (i, j) == (conjugate[i], conjugate[j]) else 3)
    )
    ordered = sorted(
        range(len(contexts)),
        key=lambda index: (
            contexts[index].panel,
            columns[contexts[index].order] if ordered_columns else 0,
            contexts[index].group,
            contexts[index].order,
        ),
    )
    references = [
        index
        for first in range(0, len(contexts[0].region_rows), cohort)
        for index in ordered
        if any(contexts[index].region_rows[first : first + cohort])
    ]
    active, programs = None, []
    for index in references:
        if index != active:
            programs.append(index)
            active = index
    programs = np.asarray(programs, np.int32)
    trace = replacement_trace(programs, slots, policy=policy)
    misses = audit_slots(programs, slots, trace)
    fetched = programs[trace[:, 1] == 0]

    def useful(indices):
        return sum(contexts[int(i)].valid_k * contexts[int(i)].valid_n for i in indices)

    vectors = sum(
        int(np.sum(context.region_rows, dtype=np.int64)) for context in contexts
    )
    macs = sum(
        int(np.sum(context.region_rows, dtype=np.int64))
        * context.valid_k
        * context.valid_n
        for context in contexts
    )
    return dict(
        cohort_context_visits=len(references),
        pe_program_events=len(programs),
        pe_program_useful_code_bytes=useful(programs),
        pe_program_padded_code_bytes=32768 * len(programs),
        context_scale_delivery_bytes=sum(
            contexts[int(i)].valid_n * 4 for i in programs
        ),
        backing_fetch_events=misses,
        backing_fetch_useful_code_bytes=useful(fetched),
        backing_fetch_scale_bytes=sum(contexts[int(i)].valid_n * 4 for i in fetched),
        backing_fetch_descriptor_bytes=64 * misses,
        backing_fill_padded_slot_bytes=33344 * misses,
        array_vectors=vectors,
        valid_macs=macs,
        fixed_argument_capacity_bytes=256 * vectors,
        ordinary_fixed_return_capacity_bytes=512 * vectors,
    )


def check_scenario(layout, layer, row, service):
    contract, r, slots = row["contract"], row["cohort_regions"], row["slots"]
    if (
        type(r) is not int
        or not 1 <= r <= layer["regions"]
        or type(slots) is not int
        or not 1 <= slots <= min(4096, layer["context_count"])
    ):
        raise ValueError("positive bounded cohort and cache capacity required")
    actual = inventory(
        layout, layer["channels"], layer["outputs"], r, slots, contract, service
    )
    if (
        actual != row["inventory"]
        or actual["argument_peak_bytes"] > contract["argument_bytes"]
        or actual["result_peak_bytes"] > contract["result_bytes"]
    ):
        raise ValueError("typed storage inventory or byte admission differs")
    if r < layer["regions"]:
        following = inventory(
            layout, layer["channels"], layer["outputs"], r + 1, slots, contract, service
        )
        if (
            following["argument_peak_bytes"] <= contract["argument_bytes"]
            and following["result_peak_bytes"] <= contract["result_bytes"]
        ):
            raise ValueError("cohort is not maximal for its reservation")
    return actual


def audit(path):
    # Keep pure byte/event arithmetic reusable by header admission audits.
    from convolution_context_headers import read_campaign

    with lines(path) as stream:
        report = json.load(stream)
    if report["status"] != "complete":
        raise ValueError("complete typed capacity campaign required")
    selected = {case["case"]: case for case in report["cases"]}
    if len(selected) != len(report["cases"]):
        raise ValueError("unique current cases required")
    methods = {}
    if len(report["input_reports"]) != 3:
        raise ValueError("packed, quadratic and local source reports required")
    for index, source in enumerate(report["input_reports"]):
        parent = ROOT / source["path"]
        if digest(parent) != source["sha256"]:
            raise ValueError("current source report changed")
        with lines(parent) as stream:
            original = json.load(stream)
        geometry = ("complex46", "quadratic49", "f2-local")[index]
        labels = [
            label
            for label, case in selected.items()
            if case["result_layout"]["input_geometry"] == geometry
        ]
        if not set(labels) <= {case["case"] for case in original["cases"]}:
            raise ValueError("requested case missing from its declared source")
        if labels:
            _, normalized = read_campaign(parent, labels)
            methods.update(normalized)
    if set(methods) != set(selected):
        raise ValueError("complete current source coverage required")
    summaries, scenarios = [], 0
    for label, case in selected.items():
        item = methods[label]
        expected_layout = dict(
            input_geometry=item["method"],
            format=item["case"].get("coordinate_state_format", "fp32"),
        )
        if (
            case["result_layout"] != expected_layout
            or case["inherited_quality"] != item["case"]["vs_native"]
        ):
            raise ValueError(
                "layout or inherited quality differs from the current numerical case"
            )
        if [layer["layer"] for layer in case["layers"]] != list(item["calls"]):
            raise ValueError("complete ordered current layer coverage required")
        grouped = defaultdict(list)
        for layer in case["layers"]:
            call = item["calls"][layer["layer"]]
            if (layer["channels"], layer["outputs"], layer["regions"]) != (
                call["input_shape"][1],
                call["output_shape"][1],
                call["input_shape"][-1] * call["input_shape"][-2] // 16,
            ):
                raise ValueError("layer geometry changed")
            if layer["recorded_fixed_return_vectors"] != call["work"].get(
                "fixed_return_vectors", call["work"]["issued_vectors"]
            ):
                raise ValueError("recorded fixed returns changed")
            contexts = item["contexts"][layer["layer"]]
            if layer["context_count"] != len(contexts):
                raise ValueError("complete context bank required")
            choices, memo = defaultdict(list), {}
            for row in layer["scenarios"]:
                check_scenario(
                    case["result_layout"],
                    layer,
                    row,
                    report["settings"]["service_storage"],
                )
                if set(row["policies"]) != {"lru", "mru", "min"}:
                    raise ValueError("complete declared cache policies required")
                for policy, events in row["policies"].items():
                    key = row["cohort_regions"], row["slots"], policy
                    if key not in memo:
                        memo[key] = event_replay(contexts, *key)
                    if events != memo[key]:
                        raise ValueError(
                            "cache/PE events differ from independent replay"
                        )
                choices[
                    row["contract"]["argument_bytes"], row["contract"]["padded_source"]
                ].append(row)
                scenarios += 1
            for key, rows in choices.items():
                one = next(row for row in rows if row["slots"] == 1)
                cap16 = max(
                    (row for row in rows if row["slots"] <= 16),
                    key=lambda row: row["slots"],
                )
                offline = min(
                    rows,
                    key=lambda row: (
                        row["policies"]["min"]["backing_fill_padded_slot_bytes"],
                        row["policies"]["min"]["pe_program_padded_code_bytes"],
                    ),
                )
                for strategy, chosen, policy in (
                    ("one-slot-LRU", one, "lru"),
                    ("cache-up-to16-LRU", cap16, "lru"),
                    ("cache-up-to16-MRU", cap16, "mru"),
                    ("offline-sampled-min-fills", offline, "min"),
                ):
                    grouped[*key, strategy].append(
                        dict(
                            layer=layer["layer"],
                            cohort=chosen["cohort_regions"],
                            slots=chosen["slots"],
                            events=chosen["policies"][policy],
                            recorded_fixed_return_vectors=layer[
                                "recorded_fixed_return_vectors"
                            ],
                        )
                    )
        for (budget, padded, strategy), rows in grouped.items():
            summaries.append(
                dict(
                    case=label,
                    result_layout=case["result_layout"],
                    budget=budget,
                    padded_source=padded,
                    strategy=strategy,
                    inherited_quality=case["inherited_quality"],
                    layers=rows,
                    totals={
                        key: sum(row["events"][key] for row in rows)
                        for key in rows[0]["events"]
                    },
                )
            )
    return dict(parent_sha256=digest(path), scenarios=scenarios, summaries=summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "convolution_context_headers.py",
            "convolution_residency.py",
            "operand_replacement.py",
            "audit_bf16_control_headers.py",
            "audit_coherent46_headers.py",
            "compare_bf16_resource_controls.py",
            "statistical_jsonl.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    result = audit(args.source)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            **provenance,
            **result,
            limitations=[
                "Independent logical byte/admission and cache/PE-event checks only; physical banks, throughput, optimal aliasing and energy are not established.",
                "The sampled offline bound minimizes equal-slot padded fills with future knowledge, not unequal useful-tail payloads or a deployable adaptive policy.",
                "Inherited quality belongs to each earlier uniform R16 numerical policy; no new larger-cohort forward or additive per-layer quality follows.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
