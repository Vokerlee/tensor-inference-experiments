"""Frozen numerical first-write control and matched current-header service.

First-stripe zero selection is known architectural practice, not claimed novel.
The current model is NOT rerun by this probe. Extra predicates/controls are paid;
abstract service is not chip time, energy or complete-layer throughput.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from audit_coherent46_headers import audit
from coherent46_receiver import PEAK_FIELDS, prepare, replay
from coherent_update_service import Contract, simulate as update
from column_inverse_service import program, simulate as inverse
from complex_winograd import ORBITS
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from ordered_column_inverse import COLUMNS, column_orbits
from probe_coherent46_receiver import SOURCES as FROZEN_SOURCES
from probe_spatial_digit_quality import error_record
from profile_coherent_service import select
from profile_column_inverse_service import CONTRACTS
from statistical_jsonl import lines

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            *FROZEN_SOURCES,
            "coherent_update_service.py",
            "column_inverse_service.py",
            "profile_coherent_service.py",
            "profile_column_inverse_service.py",
            "audit_coherent46_headers.py",
            "audit_joint_column_storage.py",
            "audit_typed_convolution_storage.py",
            "statistical_jsonl.py",
        )
    )
)
CHANGED_WORK = {
    "coordinate_state_initialization_bytes",
    "coordinate_state_read_bytes",
    "coordinate_state_to_fp32_values",
}


def compare_frozen(patches, prepared, reference, format):
    settings = dict(
        source_guard="sum-aware",
        state_format=format,
        inverse_layout="ordered-column-rows",
    )
    old = replay(patches, prepared, **settings)
    new = replay(patches, prepared, **settings, state_initialization="first-write")
    if not np.array_equal(old.output.view(np.uint32), new.output.view(np.uint32)):
        raise ValueError("first-write changed frozen output words")
    if old.source_statistics != new.source_statistics:
        raise ValueError("first-write changed source/panel encodings")
    for key, value in old.work.items():
        if (
            key not in PEAK_FIELDS
            and key not in CHANGED_WORK
            and new.work[key] != value
        ):
            raise ValueError("unrelated product, encoding or inverse work changed")
    count = 36 * len(patches) * prepared.outputs
    width = 4 if format == "fp32" else 2
    if (
        new.work["coordinate_first_write_values"] != count
        or new.work["coordinate_state_initialization_bytes"] != 0
        or new.work["coordinate_state_read_bytes"]
        != old.work["coordinate_state_read_bytes"] - count * width
        or new.work["coordinate_state_to_fp32_values"]
        != old.work["coordinate_state_to_fp32_values"] - count * (format != "fp32")
    ):
        raise ValueError(
            "first-write initialization/read/conversion accounting changed"
        )
    metrics, per_region = error_record(new.output, reference)
    return dict(
        format=format,
        output_identity=array_identity(new.output),
        metrics=metrics,
        per_region_sse=per_region.tolist(),
        words_codes_scales_and_other_work_exact=True,
        source_statistics_sha256=hashlib.sha256(
            json.dumps(old.source_statistics, sort_keys=True).encode()
        ).hexdigest(),
        explicit_work=old.work,
        first_write_work=new.work,
    )


def compare_service(selected):
    contract = CONTRACTS["four-rows-four-arithmetic"]
    settings = selected["cohort_plan"]["settings"]
    if (
        settings["row_engines"] != contract.engines
        or settings["memory"]["queue_vectors"] != 32
    ):
        raise ValueError("matched source engine/queue capabilities required")
    rank = {(i, j): index for index, (i, j, _) in enumerate(ORBITS)}
    results = []
    for label, initialization, zero in (
        ("explicit-zero", "explicit-zero", None),
        ("first-write-shared-zero", "first-write", None),
        ("first-write-dedicated-zero", "first-write", 1),
    ):
        update_contract = Contract(
            arithmetic_vectors=contract.arithmetic,
            conversion_vectors=contract.conversion,
            queue_packets=32,
            zero_vectors=zero,
        )
        columns = []
        for column in COLUMNS:
            indices = [rank[i, j] for i, j, _ in column_orbits(column)]
            groups = tuple(
                tuple(group[index] for index in indices) for group in selected["groups"]
            )
            received = update(
                groups,
                selected["outputs"],
                "fp16",
                update_contract,
                initialization=initialization,
            )
            transformed = inverse(program(column, "fp16"), selected["rows"], contract)
            columns.append(dict(column=column, update=received, inverse=transformed))
        arrays = sum(c["update"]["array_vectors"] for c in columns)
        if arrays != selected["array_vectors"]:
            raise ValueError("first-write changed actual ordinary return stream")
        init = sum(c["update"]["initialization_slots"] for c in columns)
        updates = sum(c["update"]["coordinate_schedule_slots"] for c in columns)
        inverses = sum(c["inverse"]["slots"] for c in columns)
        predicates = max(
            c["update"]["first_write_predicate_register_bytes"] for c in columns
        )
        inventory = selected["cohort_plan"]["inventory"]
        results.append(
            dict(
                label=label,
                update_contract=asdict(update_contract),
                inverse_contract=asdict(contract),
                initialization_slots=init,
                update_slots=updates,
                inverse_slots=inverses,
                strict_slots=init + updates + inverses,
                fixed_return_vectors=arrays,
                extra_predicate_register_bytes=predicates,
                fits_recorded_cohort_with_extra_predicates=inventory[
                    "result_peak_bytes"
                ]
                + predicates
                <= settings["memory"]["result_bytes"],
                columns=columns,
            )
        )
    return dict(
        **{k: v for k, v in selected.items() if k != "groups"}, variants=results
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--current", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads(args.parent.read_text())
    if parent["status"] != "complete":
        raise ValueError("complete frozen parent required")
    work = ROOT / parent["work_report"]
    if digest(work) != parent["work_report_sha256"]:
        raise ValueError("frozen parent work identity changed")
    with lines(args.current) as stream:
        current = json.load(stream)
    audited = audit(args.current)
    witnesses = select(args.current, current, label="coherent46-budget-fp16")
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="running",
        **provenance,
        parent_report=str(args.parent.resolve().relative_to(ROOT)),
        parent_sha256=digest(args.parent),
        current_report=str(args.current.resolve().relative_to(ROOT)),
        current_sha256=digest(args.current),
        current_header_audit=audited,
        operators=[],
        witnesses=[],
        limitations=[
            "Known first-stripe/first-contribution control, not a novel quantizer. Frozen operators only: no new full current model quality execution.",
            "First FP32 zero canonicalization precedes typed rounding. Compare/select and a metadata acquire consume explicit opportunities; fixed128-lane predicates add512B at queue32. Dedicated zero logic is an architecture variant, not free.",
            "Host owns one byte per validity flag and per mask lane, included in owned bytes. The separately modeled hardware stores a per-packet128bit predicate. Host allocation is not physical SRAM.",
            "Per-cohort payload initialization is removed; common scheduler metadata setup is outside both service variants, and no energy is assigned to it. First-acquire checks/locks use a declared finite metadata port.",
            "Service uses exact recorded return/support streams and cohorts; the predicate fit check is only an incremental result-arena check, not a new independent complete admission, bank or pipeline proof. Baseline plans remain unmodified.",
            "No source/statistics, weight setup, final bias/retirement or shared vector users are included in strict consumer sums. Slots are abstract, not chip clocks or hardware energy.",
            "No model, capture or output tensor archive is created.",
        ],
    )
    for identity, data, weight, bias in operators(ROOT, work):
        prepared = prepare(weight, bias, weight_guard="sum-aware")
        record = dict(**identity, shape=list(data["patches"].shape), cases=[])
        for format in ("fp32", "fp16", "bf16"):
            record["cases"].append(
                compare_frozen(
                    data["patches"], prepared, data["reference_fp64"], format
                )
            )
        result["operators"].append(record)
        save_report(args.output / "report.json", result)
    result["witnesses"] = [compare_service(item) for item in witnesses]
    result["status"] = "complete"
    save_report(args.output / "report.json", result)
    print(
        "FIRST_WRITE",
        len(result["operators"]),
        "frozen operators;",
        len(witnesses),
        "current service witnesses",
        flush=True,
    )


if __name__ == "__main__":
    main()
