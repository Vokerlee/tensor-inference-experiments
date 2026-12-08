"""Current-header update/inverse witnesses with paid finite row-engine ports."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

from array_evidence_audit import digest
from audit_coherent46_headers import audit
from coherent_update_service import Contract as UpdateContract, simulate as update
from column_inverse_service import Contract, program, simulate
from complex_winograd import ORBITS
from experiment_evidence import save_report, source_provenance
from ordered_column_inverse import COLUMNS, column_orbits
from profile_coherent_service import select
from statistical_jsonl import lines

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = {
    "one-row-one-arithmetic": Contract(),
    "one-row-four-arithmetic": Contract(
        arithmetic=4, conversion=2, register_reads=4, register_writes=4
    ),
    "four-rows-four-arithmetic": Contract(
        engines=4, arithmetic=4, conversion=2, register_reads=4, register_writes=4
    ),
    "four-rows-shared-conversion": Contract(
        engines=4, arithmetic=4, conversion=None, register_reads=4, register_writes=4
    ),
    "four-rows-eight-arithmetic": Contract(
        engines=4,
        arithmetic=8,
        conversion=2,
        spatial_reads=2,
        spatial_writes=2,
        register_reads=8,
        register_writes=8,
    ),
    "eight-rows-eight-arithmetic": Contract(
        engines=8,
        arithmetic=8,
        conversion=2,
        spatial_reads=2,
        spatial_writes=2,
        register_reads=8,
        register_writes=8,
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--case", default="coherent46-rowwise-fp16")
    parser.add_argument("--contract", choices=tuple(CONTRACTS))
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "profile_coherent_service.py",
            "coherent_update_service.py",
            "column_inverse_service.py",
            "ordered_column_inverse.py",
            "packed_complex_inverse.py",
            "coordinate_state.py",
            "complex_winograd.py",
            "audit_coherent46_headers.py",
            "audit_joint_column_storage.py",
            "audit_typed_convolution_storage.py",
            "statistical_jsonl.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    with lines(args.source) as stream:
        source = json.load(stream)
    audited = audit(args.source)
    witnesses = select(args.source, source, label=args.case)
    selected_contracts = (
        CONTRACTS
        if args.contract is None
        else {args.contract: CONTRACTS[args.contract]}
    )
    if any("cohort_plan" in witness for witness in witnesses) and args.contract is None:
        parser.error("a planned cohort requires an explicit matching service contract")
    rank = {(i, j): index for index, (i, j, _) in enumerate(ORBITS)}
    result = dict(
        status="complete",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        current_header_audit=audited,
        witnesses=[],
        limitations=[
            "Abstract vector-service opportunities with unit stage latency, not chip clocks, optimal scheduling, energy or complete-layer timing. Source production, weight setup, common bias and final retirement are additional.",
            "Update packets retain finite ownership, versions, locks and descriptor queue. Each declared physical piece pays its ordinary128-FP32 return; three-product fallbacks keep raw prefixes. All K updates drain before each column inverse; the next column starts after inverse completion. No overlap is credited.",
            "Inverse engine has one broadcast input/temporary scratch vector and4/8 vertical vectors. Scratch loads wait for all consumers; spatial targets are read into scratch, receive one/two literal FP32 operations and write once. This mapping is numerically checked, not implemented RTL or the host array path's physical traffic.",
            "Dedicated capacities/independent ports are assumptions. More row engines cost fixed128-lane register capacity, even for an N tail; existing row scratch reservations can be reused only because update/inverse phases do not overlap.",
            "Shape/support extrema select finite witnesses, not online policies or representative layer averages. Current quality belongs to the source campaign.",
        ],
    )
    for selected in witnesses:
        rows, outputs = selected["rows"], selected["outputs"]
        item = {key: value for key, value in selected.items() if key != "groups"}
        item["contracts"] = []
        for label, contract in selected_contracts.items():
            update_contract = UpdateContract(
                arithmetic_vectors=contract.arithmetic,
                conversion_vectors=contract.conversion,
                queue_packets=32,
            )
            if "cohort_plan" in selected:
                settings = selected["cohort_plan"]["settings"]
                if (
                    settings["row_engines"] != contract.engines
                    or settings["memory"]["queue_vectors"]
                    != update_contract.queue_packets
                    or settings["format"] != "fp16"
                    or settings.get("inverse_layout", "ordered-column-rows")
                    != "ordered-column-rows"
                ):
                    raise ValueError(
                        "service queue/engines must match admitted row-wise state"
                    )
            columns, operations = [], Counter()
            init = update_slots = inverse_slots = arrays = 0
            for column in COLUMNS:
                indices = [rank[i, j] for i, j, _ in column_orbits(column)]
                groups = tuple(
                    tuple(group[index] for index in indices)
                    for group in selected["groups"]
                )
                received = update(
                    groups,
                    outputs,
                    "fp16",
                    update_contract,
                    product_layout=selected.get("service_layout", "karatsuba"),
                    karatsuba_sign=selected.get("karatsuba_sign", 1),
                )
                transformed = simulate(program(column, "fp16"), rows, contract)
                init += received["initialization_slots"]
                update_slots += received["coordinate_schedule_slots"]
                inverse_slots += transformed["slots"]
                arrays += received["array_vectors"]
                operations.update(transformed["resource_vector_operations"])
                columns.append(
                    dict(
                        column=column,
                        canonical_orbit_indices=indices,
                        update=received,
                        inverse=transformed,
                    )
                )
            if arrays != selected["array_vectors"]:
                raise ValueError("column permutation changed actual fixed returns")
            if (
                operations["spatial-read"] != 40 * rows
                or operations["spatial-write"] != 56 * rows
            ):
                raise ValueError("spatial register mapping omitted transactions")
            item["contracts"].append(
                dict(
                    label=label,
                    inverse_contract=asdict(contract),
                    update_contract=asdict(update_contract),
                    initialization_slots=init,
                    coordinate_update_slots=update_slots,
                    inverse_slots=inverse_slots,
                    strict_phase_witness_slots=init + update_slots + inverse_slots,
                    fixed_return_vectors=arrays,
                    inverse_resource_vector_operations=dict(operations),
                    spatial_valid_read_bytes=40 * rows * outputs * 4,
                    spatial_valid_write_bytes=56 * rows * outputs * 4,
                    allocated_inverse_register_capacity_bytes=8
                    * 128
                    * 4
                    * contract.engines,
                    active_inverse_register_values=min(contract.engines, rows)
                    * 8
                    * outputs,
                    columns=columns,
                )
            )
        result["witnesses"].append(item)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(args.output / "report.json", result)
    print(
        "COLUMN_INVERSE_SERVICE_WITNESSES",
        len(witnesses) * len(selected_contracts),
        flush=True,
    )


if __name__ == "__main__":
    main()
